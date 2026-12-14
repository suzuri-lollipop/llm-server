# GPU P2P が「有効に見えるのに壊れる」問題 — 原因と有効化手順

対象機: RTX PRO 4000 Blackwell (sm_120) ×2、PCIe `0000:84:00.0` / `0000:88:00.0`、
Intel VT-d 有効、カーネル `7.0.0-44-generic`。

## 症状

- `nvidia-smi topo -p2p r` → `OK`、`cudaDeviceCanAccessPeer` → 1、
  `cudaDeviceEnablePeerAccess` → `no error`、`nvidia-smi -q` の Peer Type → `Direct Connected`。
- しかし **GPU0 のカーネルが GPU1 のメモリを読むと garbage**（帯域は ~59 GB/s 出る）。
- `cudaMemcpyPeer` / `cudaMemcpyAsync(D2D, Default)` も garbage。
- **host ↔ peer の memcpy だけは正常**（copy engine 経由）。

このためピアエキスパートティア（GPU1 に置いた重みを GPU0 のカーネルが直接読む）は
出力を破損する。本エンジンは起動時の **P2P カーネル読み取りセルフテスト**
（`lk_cuda_peer_selftest`）でこれを実測し、失敗したら単一 GPU ティアへ自動フォールバックする
（ログ: `P2P kernel read self-test FAILED ... falling back`）。

## 原因（実機で確定）

`tools/diag/p2p_probe.cu` の結果:

```
canAccessPeer 0->1=1 1->0=1
enablePeer(0->1)=no error
sync H2D->d1 then D2H readback: bad=0      ← host↔peer memcpy は正常
KERNEL peer read (d1->d0): bad=1047527     ← カーネル直接読み取りは garbage
async D2D Default peer->local: bad=1047527
cudaMemcpyPeer explicit: bad=1047527
async H2D->peer (dev0 stream): bad=0
```

システム側:

```
/proc/cmdline: iommu 無指定（カーネル既定）
/sys/class/iommu: dmar0 dmar1                 ← Intel VT-d 有効
/sys/kernel/iommu_groups: 132 グループ
GPU 84:00.0 → group 19 type DMA-FQ           ← strict translated（identity ではない）
GPU 88:00.0 → group 20 type DMA-FQ
/boot/config: CONFIG_INTEL_IOMMU_DEFAULT_ON=y, CONFIG_IOMMU_DEFAULT_DMA_LAZY=y
nvidia-smi topo -m: GPU0↔GPU1 = PHB（CPU ホストブリッジ経由）
PCIe ツリー: [0000:80]─02.0─[84]─00.0 / [0000:80]─03.0─[88]─00.0
```

**結論**: IOMMU が translated mode（DMA-FQ）で動作しており、別 IOMMU グループ間の
P2P トランザクションが正しくマッピング／ルーティングされない。`canAccessPeer` は
トポロジベースの判定で、実際の DMA ルーティングを保証しない。host↔peer memcpy は
ドライバが copy engine 用に正しく DMA マップするため動くが、カーネルのピア直接ロードや
D2D コピーは IOMMU に遮断され garbage になる。PHB 接続（ルートコンプレックス経由）も
P2P が成立しにくい要因。

## 有効化手順（root + 再起動が必要）

### 方法 A（推奨）: IOMMU を passthrough にする

DMA を identity マップにし、P2P を可能にする。仮想化用 IOMMU は残る。

```sh
sudo sed -i 's/GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"/GRUB_CMDLINE_LINUX_DEFAULT="quiet splash iommu=pt"/' /etc/default/grub
sudo update-grub
sudo reboot
```

### 方法 B: IOMMU を完全に無効化

```sh
# /etc/default/grub の GRUB_CMDLINE_LINUX_DEFAULT に intel_iommu=off を追加
sudo sed -i 's/GRUB_CMDLINE_LINUX_DEFAULT="quiet splash"/GRUB_CMDLINE_LINUX_DEFAULT="quiet splash intel_iommu=off"/' /etc/default/grub
sudo update-grub
sudo reboot
```

> 注意: IOMMU 無効化は DMA 保護・VFIO/仮想化に影響する。常用マシンでは方法 A を推奨。

### 再起動後の検証

```sh
# 1) IOMMU ドメインが identity/passthrough になったか
cat /sys/kernel/iommu_groups/*/type | sort | uniq -c
#    DMA-FQ が消え identity（またはグループ自体が削減）になれば OK

# 2) P2P プローブ（カーネル直接読み取りが bad=0 になるか）
bash tools/diag/build_p2p_probe.sh
/tmp/p2p_probe
#    "KERNEL peer read (d1->d0): bad=0" かつ "cudaMemcpyPeer explicit: bad=0" なら成功

# 3) エンジンのセルフテスト（起動ログ）
#    "P2P kernel read self-test FAILED" が出なければピアティアが有効になる
```

### まだ bad=0 にならない場合: ACS を無効化

ブリッジの ACS (Access Control Services) が P2P を上流にリダイレクトしている可能性。
GPU 直上のブリッジ `0000:80:02.0` / `0000:80:03.0` の ACS Control をクリア:

```sh
# ACS Capability の Control レジスタ（ECAP_ACS+0x6）を 0 に
sudo setpci -s 0000:80:02.0 ECAP_ACS+0x6.w=0000
sudo setpci -s 0000:80:03.0 ECAP_ACS+0x6.w=0000
# ルートポート側も必要なら
sudo setpci -s 0000:80:00.0 ECAP_ACS+0x6.w=0000
/tmp/p2p_probe   # 再検証
```

ACS 無効化は再起動で戻る（永続化は GRUB の `pcie_acs_override=downstream` 等。
Ubuntu generic カーネルは未対応の場合あり）。

> ルートコンプレックス自体が P2P 転送に対応しない芯片の場合、IOMMU/ACS を変えても
> 成立しないことがある。その場合は NVLink（本機は無し）か、host 経由ステージングになる。

## 本エンジンでの扱い

- ピアティアは `lk_cuda_peer_selftest` が **実際にカーネルでピアメモリを読んで検証**し、
  合格したときのみ有効化。不合格なら単一 GPU に自動フォールバック（出力破損を防ぐ）。
- 手動で無効化: 環境変数 `LK_NO_PEER=1`。
- P2P が成立するマシンでは、ピアヒットをローカルスクラッチへ D2D コピーしてから
  カーネルが読む（`stage_slot`）。直接カーネル読み取りが garbage になる環境への保険。

## 再現プローブ

`tools/diag/p2p_probe.cu`（ビルド: `tools/diag/build_p2p_probe.sh`）。
カーネル直接読み取り・各種 memcpy・ポインタ属性を一段ずつ検証し、bad 件数を出力する。

---

## 第2の原因: BAR1 = 256MB（Resizable BAR 未有効）

`intel_iommu=off` で P2P カーネル読み取り自体は正常化した（probe bad=0）。しかし
**大きなピアティアは依然破損**する。追加調査で判明:

```
/sys/bus/pci/devices/0000:84:00.0/resource1_resize = 0x000000000000ffc0
  → サポートサイズ bit6..15 = 64MB,128MB,256MB,512MB,1GB,2GB,4GB,8GB,16GB,32GB
現在 BAR1 (Region 1) = 256MB
/proc/driver/nvidia/params: EnableResizableBar: 0   ← ドライバの ReBAR 無効
```

実測（`tools/diag/p2p_bar.cu` / `p2p_large.cu`）:
- 256MB のピア割り当て: 全オフセットでカーネル読み取り bad=0
- 1GB 以上のピア割り当て: `cudaMalloc` が out of memory、または確保できても
  256MB を超えるオフセットの読み取りが garbage

**結論**: P2P でピア VRAM を読むには相手 GPU の BAR1 窓にマップできる必要がある。
BAR1 が 256MB だと、ピアエキスパートティア（24GB）の大部分が窓外になり garbage。
isolated な 4MB テストが通ったのは窓内だったため。

### 有効化（Resizable BAR）

GPU は 32GB まで BAR1 拡大に対応（resource1_resize）。以下で全 VRAM を P2P マップ可能に:

1. **BIOS**: `Above 4G Decoding` を有効（あれば `Re-Size BAR Support` も有効）。
2. **NVIDIA ドライバパラメータ**:
   ```sh
   echo 'options nvidia NVreg_EnableResizableBar=1' | sudo tee /etc/modprobe.d/nvidia-rebar.conf
   sudo update-initramfs -u   # nvidia が initramfs に含まれる場合
   sudo reboot
   ```
3. **検証**:
   ```sh
   grep EnableResizableBar /proc/driver/nvidia/params   # → 1
   nvidia-smi -q | grep -A3 "BAR1 Memory"               # Total が ~24GB になれば成功
   bash tools/diag/build_p2p_probe.sh
   /tmp/p2p_bar    # 20GB peer malloc OK、全オフセット bad=0 なら成功
   ```

BIOS の Above 4G Decoding が無い/変更できない場合、runtime に BAR1 を書き換える方法もあるが
（`echo 32768 > /sys/bus/pci/devices/0000:84:00.0/resource1_resize`、要 root・GPU unbind）、
nvidia ドライバが BAR を保持中は通常 -EBUSY で失敗するため推奨しない。

### ReBAR が使えない場合の代替

- ピアティアを BAR1 窓内（~200MB ≈ 50 エキスパート）に制限する（効果は僅少）。
- ピア VRAM をティアに使わず、**GPU1 を独立した計算デバイスとして層分割実行**する
  （各 GPU が自分のローカル VRAM を読むので P2P 不要）。要 refactor。
- 単一 GPU + host RAM エキスパート（現状の安全なフォールバック）。

### エンジンの自動保護

`lk_cuda_peer_selftest` は小さなカーネル読み取りを検証するが、**BAR1 窓の問題は
大容量割り当てでのみ顕在化**するため、セルフテスト合格でも大容量ピアは破損しうる。
ReBAR 未有効が検出された場合（BAR1 < ピアティア必要量）はピアティアを無効化するのが安全。

---

## 最終結論 (2026-12-15): PHB では「ピア読み取り」は逆効果、「ピア計算」が正解

`intel_iommu=off` + Resizable BAR (BAR1=32GB) で P2P の**正しさ**は解決した (20GB ピア確保・全オフセット bad=0)。
しかし**帯域**を実測すると:

| 経路 | 帯域 |
| :-- | :-- |
| host → dev0 (H2D DMA) | **11.4 GB/s** |
| peer1 → dev0 (D2D / cudaMemcpyPeer) | **10.2 GB/s** |
| カーネルが peer メモリを直接読み (per-pair MoE) | **5.3 GB/s** |
| dev0 ローカル D2D | 277 GB/s |

つまり **PHB (CPU ホストブリッジ経由) の P2P は host DMA より遅く**、ピア VRAM を GPU0 のカーネルが読む
「読み取りピアティア」は host RAM エキスパートより低速だった (以前の見かけ 59 GB/s は garbage 読み取りのアーティファクト)。

**解決策 = compute peer**: ピアエキスパートを GPU1 に配置し、**GPU1 上で MoE カーネルを実行**する
(各 GPU が自分のローカル HBM 160 GB/s を読む)。P2P 読み取りを一切使わないので PHB 帯域問題を回避。
活性化的には `cudaDeviceEnablePeerAccess` + 起動時セルフテスト / 帯域ガードを通る必要があるが、
計算自体はローカルなので低速 P2P でも問題ない。

実装: `alloc_peer_tier` が帯域・BAR1・カーネル読み取りを検証し、compute peer を構成。
`LK_NO_PEER=1` で無効化。単一 GPU / P2P 不可時はローカルティアへ自動フォールバック。

この構成 + DFly2 投機デコード + バックグラウンドフィルで、8 ストリーム集計 68.6 tok/s (要求ごと 8.6)、
並列時の要求ごと速度半減問題は解消 (`docs/hy4-flash.md` §5)。
