# 3DGS：照片级外观做出来了

> 产物：`out/classroom_gs.splat`（12 MB）、`out/classroom_gs.ply`（88 MB）、`out/教室_对比.png`
> 脚本：`tools/gs_train.py` → `tools/render_views.py` → `tools/ply2splat.py`

## 结论先说

**在训练覆盖的轨迹上，它跟现实几乎一样。** 留出帧（没参与训练）的渲染和真实照片并排，
桌椅、笔记本、红色 LED 时钟的位置和材质都对得上。

**离开那条轨迹就散架。** 绕场渲染出来的是雾和拉丝——这是位姿漂移的直接后果。

## 实测数字

| 指标 | 值 |
|---|---|
| 留出 PSNR（48 视角） | **30.46 dB** |
| 留出 PSNR（8 视角） | **29.43 dB** |
| 留出 PSNR（4 视角） | 26.81 dB |
| 高斯数量 | 371,560 |
| 训练步数 | 30,000 |
| 覆盖帧 | **871–1060，190 帧 = 47 秒** |
| 训练用时 | 约 80 分钟（RTX 3060） |
| 对比基准 | 本项目历史最好 34.65 dB（vid10，248 帧） |

## 这次为什么能跑通

之前所有 3DGS 尝试都卡在**没有位姿**。这次补了三样：

| 步骤 | 做了什么 | 结果 |
|---|---|---|
| 1 | pycolmap 跑 SfM（冻结内参 + 强制回环配对） | 190 帧连续注册 |
| 2 | 用像素深度与 SfM 点深度的比值定尺度 | **0.5583**，散度 4.5%，83,021 个观测 |
| 3 | **重建 `init.npz`** | 见下 |

### 第 3 步是关键的坑

`gs_train.py` 从 `init.npz` 读两个东西：初始点云（米制）和 `scale`（把 COLMAP 单位换成米）。

原来的 `init.npz` 是**旧位姿链**算的，`scale = 0.4477`，而这次 SfM 实测 **0.5583**——
**差 20%，是两次不同的解算**。更麻烦的是它的点云来自旧链，跟这次的相机不在同一个坐标系。

直接拿去训练，等于把高斯撒在错的位置上。

所以我用**这次 SfM 的 17,417 个三维点**重建了 `init.npz`：

```python
xyz = rec.points3D 的坐标 × 0.5583      # SfM 单位 → 米
rgb = rec.points3D 的颜色
scale = 0.5583
```

旧文件备份为 `data/classroom10b/init_legacy.npz`。

训练开始时打印的 `metric scale 0.5583 m/unit` 就是这一步生效的证据。

## 看图判断，不只看 dB

`tools/render_views.py` 输出的三联图是 **真实 | 渲染 | 差异**。看 `view016`：

| | 真实照片 | 3DGS 渲染 |
|---|---|---|
| 桌子 | 浅木色弧面、白色细腿 | ✓ 一致，略糊 |
| 椅子 | 白色网孔靠背 + 灰坐垫 | ✓ 网孔纹理都在 |
| 笔记本 | 黑色打开，中部桌上 | ✓ 位置一致 |
| LED 时钟 | 红色，右上 | ✓ 位置一致，数字模糊 |
| 墙面 | 白、有竖向浅灰拼缝 | ✓ 拼缝可见 |

差异图整体是暗的（误差小），亮的地方集中在**椅背边缘和桌沿**——就是模糊造成的。

## 为什么糊

位姿漂移 **2.95 mm/帧，190 帧累计 0.56 m**。同一个椅背在不同帧里被放到相差几厘米的位置，
高斯只能摊大来同时覆盖所有投影 → 边缘糊、细节丢。

这也解释了绕场渲染为什么是雾：轨迹外的空间从来没有被约束过，摊大的高斯在那里互相叠加。

## 怎么查看

**`.splat`（推荐）**
- 打开 <https://superspl.at/editor>（SuperSplat，浏览器里跑）
- 把 `out/classroom_gs.splat` 拖进去
- 左键拖动转视角，滚轮缩放

**`.ply`（88 MB）**
能被大部分高斯查看器读，体积大但保留完整参数。

## 覆盖范围和空洞

- **有内容**：帧 871–1060 走过的这 47 秒里相机看到的所有表面
- **没内容**：轨迹外的角度、被家具挡住的区域、相机没转过去的方向

这不是"补全"，是**没有**。要更多，只能拍更多，或者把位姿漂移压下去重跑。

## 下一步能怎么更好

| 做法 | 预期收益 | 成本 |
|---|---|---|
| 更长的注册序列 | 覆盖更大 | 需要更好的 SfM 参数，成功率未知 |
| 联合优化位姿 | 减轻糊 | 文档记录过这条路掉到 24.37 dB，**不看好** |
| 分 60 帧短窗重训再合并 | 段内漂移小，边缘更利 | 约 30 分钟/段，段间接缝是问题 |
| 拍摄时贴墙环拍 + 抬头 | 从根上解决 | 需要重拍 |

## 复现

```bash
# 1. SfM（约 40 分钟）
python tools/sfm_run.py --root data/classroom10b --stride 2

# 2. 定尺度（秒级）
python tools/sfm_scale.py --model out/_sfm_probe/sparse/0

# 3. 装输入（重建 init.npz + 拷贝 colmap 重建）
#    见本文第三节

# 4. 训练（约 80 分钟）
python tools/gs_train.py --root data/classroom10b --out out/classroom_gs.ply \
    --steps 30000 --holdout-every 8

# 5. 验收 + 导出
python tools/render_views.py --root data/classroom10b --ply out/classroom_gs.ply \
    --views holdout --count 8 --holdout-every 6
python tools/ply2splat.py   # 注意：它只吃普通点云；高斯要用 sbspipe.plyio.write_splat_gaussians
```
