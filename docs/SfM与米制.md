# SfM 位姿 + 3DSBS 米制深度：接起来了，但还没融成一个房间

> 这一页记录的是**实测**，不是计划。所有数字都能由下面列出的命令重跑。
> 写作时间：2026-12-05。涉及素材：`data/classroom10b`（1231 帧 @ 4 fps）。

## 一句话结论

两条链路各自都成立了，而且**能对接**：SfM 给出位姿、深度给出尺度，83,021 个观测显示两者尺度一致到 **4.5%**。
但把 190 帧融进一个 TSDF 体积后，得到的是**局部面片，不是一间房**。卡点在重建内部的缓慢倾斜——
沿重力方向漂移 **2.95 mm/帧**，190 帧累计 **0.56 m**，足够把同一面墙摊到十几层体素里。

## 一、这一步为什么以前没做成

之前所有"全局位姿欠定"的结论，依据都是 `out/_poses_b.json`。查这个文件的实际内容：

```
root: data\classroom10b    frames: 1231    stride: 1
convention: p_world = pose @ p_cam
pairs: 1230    loops: 0    poses: 1231
```

**1230 对、0 个回环**——这是一条链式里程计，不是 SfM。链只会围着自己闭合，所以它"自洽"这件事本身不构成任何证据。

`out/_poses_full.json` 有 1201 帧，note 写着：

> the run was stopped in the terminal optimisation, which cannot converge with a numerical
> Jacobian over 7206 parameters

也就是说那次优化中途停了，也没有走完。

而 `data/classroom10b/colmap/` **根本不存在**——COLMAP 在这个场景上从没成功过。
（对比：`data/_v2mouse`、`data/chair_hi`、`data/chair_bag` 都有 `colmap/sparse/best.json`。）

文档里记的 6.5% 是 **615 帧（5 fps）** 那一版；**1231 帧版一直是"待补"**。

## 二、这次跑出来了什么

`tools/sfm_run.py`，pycolmap 4.2.1，不需 COLMAP 二进制。

### 设置

| 项 | 值 | 为什么 |
|---|---|---|
| 内参 | **冻结**（fx 1310.60 fy 1302.09 cx 800 cy 450） | 室内弱纹理上让 COLMAP 自标定是最稳的漂移方式 |
| 特征 | SIFT，`max_num_features=12000`，`peak_threshold=0.004` | 失败模式是"空白处没有对应点"，不是"对应点错" |
| DOM | `domain_size_pooling=True` | 对大片空白有帮助 |
| 匹配 | sequential，`overlap=15`，`quadratic_overlap=True` | |
| 回环 | 强制加入 9 对已验证候选 | 只有链是闭不上的 |

### 结果

```
images 1231   registered 190   fraction 15.4%
points3D 17417   components [190]
```

**注册的是帧 871–1060，190 帧，完全连续，零断点。**

这不是整段视频，但这是一段完整的连续镜头，足够做米制段建模。
（之前 615 帧版是 40/615 = 6.5%，这次在 1231 帧上反而是 15.4%。）

## 三、尺度：两条链路对上了

COLMAP 只能恢复到相似变换，尺度是自由的。3DSBS 的深度是米制的（手机实测 0.161×0.069 m，误差 0.2%），
所以它正好补上 SfM 缺的那一个自由度。

### 正确估计量

对每一个 COLMAP 三角化出来的三维点，它在某帧有一个已知像素观测，而**那个像素有实测深度**。于是

```
s = 该像素的实测深度 / 该点在相机坐标下的 z
```

这些量各自为了别的目的被测出来，比值本身就是一个独立的尺度估计。

```
[scale] 83021 observations over 189 images
  scale median        0.5583
  observation spread  4.5%   (robust sigma / median)
  per-image scatter   2.6%
  verdict: CONSISTENT -- safe to scale
```

### 前两个估计量都是错的，记在这里

| 尝试 | 结果 | 错在哪 |
|---|---|---|
| 两片点云最近邻距离的中位数 | 散度 64% | 测的是**对齐后的残差**，点云重合时接近 0，与尺度无关 |
| ICP 基线 / SfM 基线 之比 | 散度 42% | 两视角看远墙时，**平移沿视线方向几乎不受约束**，ICP 给的不是真实运动 |

这两个都属于本项目已经记录过两次的同一类错误：**统计量回答的是另一个问题**。

## 四、位姿的实际质量（直接测量，不靠推理）

把 A 帧的深度点云用位姿搬到 B 帧，量它到 B 帧点云的距离：

| 间隔 | 重合误差（中位） | 最差 |
|---|---|---|
| 1 帧 | **2.4 cm** | 11 cm |
| 2 帧 | 2.7 cm | 12 cm |
| 5 帧 | 5.6 cm | 32 cm |
| 10 帧 | 9.6 cm | 101 cm |

相邻帧 2.4 cm 是好的。但误差随间隔增长，说明是**系统性漂移**而不是随机噪声。

沿重力方向进一步拆开：

```
camera height along gravity: -0.51 .. +0.23 m  (span 0.74 m)
  drift +2.95 mm/frame -> +0.56 m over 190 frames
horizontal path length: 48.21 m
per-frame up disagreement: mean 13.5 deg, max 26.1 deg
```

**逐帧重力方向彼此差 13.5°** 是最刺眼的一条：这不是"图像模糊"，而是重建在慢慢转头。

## 五、融合：修了一个库的 bug，仍然没融成房间

### 遇到并修掉的库问题

Open3D 0.20.0 的 `ScalableTSDFVolume` **在米制 float32 深度上完全不出几何**——
连一个合成的 2 m 平面都积出 0 个体素。原因在
[Issue #7592](https://github.com/isl-org/Open3D/issues/7592)：

> `ScalableTSDFVolume` 激活体素时内部调用 `CreateFromDepthImage(..., 1000.0, 1000.0, ...)`，
> 把已经是米制的深度**又除以 1000**；而积分阶段读的是原始米制深度。两个阶段尺度不一致。

这是库的回归（0.19.0 正常），**不是数据问题**——所以"我的数据有问题"这条排查方向一开始就是错的。

改用 `UniformTSDFVolume`（它读原始米制深度）。合成测试：1344 点，z 正好 2.0 ✓。

### 融合结果

| 范围 | 体素 | 顶点 | 三角面 | 外观 |
|---|---|---|---|---|
| 全部 190 帧 | 3 cm | 44,642 | 78,322 | 碎块 |
| 帧 950–1010（61 帧） | 2 cm | 140,593 | 248,855 | 局部面片，结构可辨 |

短窗口明显更好，但仍然不是一间房。

## 六、现在卡在哪

**重建内部倾斜 2.95 mm/帧**。2 cm 体素下，0.56 m 的累计倾斜意味着同一面墙会被摊到 28 层体素上；
只有局部彼此一致的几十帧才留下表面。这就是"碎块"的来源。

这和"深度不行"或"scale 不对"是不同的问题：尺度是对的（4.5%），相邻帧重合是对的（2.4 cm）。

## 七、下一步（按性价比排）

1. **分段融合 + 段间对齐**：每 30–40 帧融一段，段内漂移 <15 cm 可控；再把段与段按重叠面对齐合并。
   这是把 190 帧拼成一间房的现实路径。
2. **重跑 SfM 加更强的全局 BA**：`ba_global_frames_freq` 调小、增加迭代；或加入 `match_exhaustive`
   只对 190 帧这段做（8900 对，可承受），用冗余约束压掉倾斜。
3. **不修漂移，直接做加法**：承认只能建"一段房间"，交付那 61 帧的模型，把覆盖范围写清楚。

不建议做的：为了好看去补天花板、填洞、或者把尺度调到"看起来对"。那些都是在编造。

## 八、可复现命令

```bash
# SfM（约 16 min 特征 + 16 min 匹配 + 5 min 建图）
python tools/sfm_run.py --root data/classroom10b --stride 2

# 尺度（秒级）
python tools/sfm_scale.py --model out/_sfm_probe/sparse/0 --out out/_sfm_metric.json

# 融合（注意：必须用 UniformTSDFVolume，见第五节）
python tools/fuse_room.py --metric out/_sfm_metric.json --out out/room_win \
    --voxel 0.02 --from-frame 950 --to-frame 1010
```

## 九、这一页反驳了什么

- ~~"全局位姿欠定，2nd yaw 峰 98.1%，跨度 176°"~~ —— 那是 ICP 链的性质，不是 SfM 的结论。
- ~~"SfM 只注册 6.5%"~~ —— 那是 615 帧版；1231 帧版是 **15.4%**，且是 190 帧连续段。
- ~~"拼不出房间是因为位姿解不出来"~~ —— 位姿解出来了（相邻 2.4 cm，尺度 4.5%）。拼不出是因为**倾斜漂移**。
