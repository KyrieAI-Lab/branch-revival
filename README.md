![Branch Revival · 白纸上的枯枝长出两簇苔藓与蕨叶](docs/branch.svg)

# 枯木逢春

**拍一段桌面实景，空手放下一根想象中的树枝。** 当手指再次靠近，叶片收拢，沿着枝条躲开。等手撤走，两端一起舒展开来。

**[下载豆包工作版 · branch-revival-cycles.zip](https://github.com/KyrieAI-Lab/branch-revival/releases/latest/download/branch-revival-cycles.zip)**　·　[下载 Codex 版](https://github.com/KyrieAI-Lab/branch-revival/releases/latest/download/branch-revival.zip)　·　[版本记录](https://github.com/KyrieAI-Lab/branch-revival/releases)

你只需拍一条空手视频。Skill 跟踪手势和镜头运动，在 Blender 里生成树枝、树皮、苔藓与蕨叶，用 Cycles 逐帧渲染，再把枝叶和接触阴影合回实景。上图是拍摄示意，纸张可换成桌垫、硬皮书或有纹理的裸桌。

## 豆包工作版

1. **安装**　下载上方的 `branch-revival-cycles.zip`，将整个 ZIP 作为自定义 Skill 导入。压缩包根目录就是 `SKILL.md`。请使用能读取附件、执行 Python 并启动本机 Blender 的工作环境。
2. **拍摄**　手机横拍 16∶9，建议 1080p、30 fps，一镜到底拍 10～12 秒。前半秒留空，两指虚捏一根枝条，约第 1.4 秒轻放、松手、抬走。第 3 秒掌心朝上靠近，手指轻收再退开。然后对着落点向右绕一小段弧线，再缓缓带回，最后停稳一秒。
3. **出片**　把原视频发给豆包工作，复制下面这句话。

> 用「枯木逢春 · Blender 实渲」把这段实拍做成同款，保留我的手势和运镜，松手后让枯枝长出茂密的嫩叶，手靠近时让叶簇沿枝躲开再慢慢折返，用 Blender 建模、Cycles 逐帧渲染，只给我约十秒的纯展示视频。

成片为 **9.43 秒的无声 MP4**，1920×1080、30 fps，共 283 帧，无字幕、片头或水印。原片至少需要 9.44 秒，支持 MP4 和 MOV。尽量让桌沿或桌垫边缘留在画面里。裸桌的透视由纹理与手指落点估算，强反光、剧烈晃动和大幅变焦会影响贴合。

<details>
<summary>运行环境、手动执行与试渲</summary>

需要 Python 3.10+、[Python 依赖](skills/branch-revival-cycles/requirements.txt) 和 Blender 4.5 LTS 或兼容的 5.x 版本。渲染可以用 CPU 或支持的 GPU。安装包不含 Blender 或云算力，逐帧渲染用时取决于设备。仅能聊天、无法运行程序的环境不能完成渲染。

在仓库根目录，使用独立的 Python 环境运行以下命令。将 `input.mp4` 换成自己的实拍路径，每段新素材使用单独的空工作目录。

```sh
python -m pip install -r skills/branch-revival-cycles/requirements.txt
python skills/branch-revival-cycles/scripts/revive.py "input.mp4" --work "work/shot01" --output "output/枯木逢春.mp4"
```

若找不到 Blender，在命令末尾加 `--blender "程序绝对路径"`。只测运镜和手势时加 `--measure`。试渲可另用以下命令，按测得的落枝时刻调整帧号。

```sh
python skills/branch-revival-cycles/scripts/revive.py "input.mp4" --work "work/shot01" --preview --frames 42-46 --samples 4 --output "output/落枝试渲.mp4"
```

若渲染被中断，等原进程退出后，复用同一条命令和工作目录即可续渲。输出文件名需尚未使用。更多参数见 [豆包工作版执行说明](skills/branch-revival-cycles/SKILL.md)。

</details>

## Codex 版

适合希望先审看关键帧、调整标定或分开安排本机与远程渲染的用户。以下步骤对应 `branch-revival.zip`。

### 第一步　装好 Skill

把下面这句话发给 Codex。

```text
请用 $skill-installer 安装 https://github.com/KyrieAI-Lab/branch-revival/tree/main/skills/branch-revival
```

也可以解压 [Codex 版安装包](https://github.com/KyrieAI-Lab/branch-revival/releases/latest/download/branch-revival.zip)，把里面的 `branch-revival` 文件夹放进 `$CODEX_HOME/skills/`，默认位置是 `~/.codex/skills/`。放好后应能直接找到 `skills/branch-revival/SKILL.md`。下一轮对话即可调用。

### 第二步　拍一条就够

横屏 16∶9，建议 1080p 或更高、30 帧每秒。手机固定好，找一处柔和的侧光，横放一张 A4 白纸，四角尽量完整。纸和桌面有一点颜色差更容易定位。**不用真树枝，不用绿幕，不用准备模型。**

| 时间 | 你来做 |
| --- | --- |
| 开始 | 先拍半秒干净的桌面。 |
| 约 1.5 秒 | 拇指和食指虚捏一根树枝，从画外移进来，放到纸面。松手，移开。 |
| 约 3 秒 | 再伸手向枝条靠近，稍停一拍，给叶片留出躲闪的时间。 |
| 接下来 | 慢慢收回手，保持机位，最后至少留一秒看枝叶停稳。 |
| 10～12 秒 | 停止录制，保留原视频。全程一镜到底。 |

时间是拍摄提示。早一点或晚一点都能按实拍调整。已有素材也可以直接发给智能体检查。没有落枝手势时，可以让枯枝从第一帧就躺在桌上。

### 第三步　发视频，说一句

> 请用 $branch-revival 把这段实拍做成枯木逢春。让叶片跟着我的手势收拢、沿枝躲开，再慢慢折返。先给我看落枝和停稳图、原速躲闪小样，确认后再出高码率 1080p 成片。

还没拍时，直接问「$branch-revival，我要怎么拍？」就行。想交给智能体连续完成，可以把最后一句改为「请你检查小样，没问题就完成整段」。

默认输出约 **9.43 秒**的横屏 MP4，1920×1080、30 fps、BT.709 SDR、无声。可以另配自己有权使用的音轨。需要 4K 时建议用 4K 原片并预留更多算力。

### 开始前需要什么

拍摄者只需提供实拍。执行制作的电脑或已授权的渲染端还需要下列工具。可以让智能体先检查环境。

- Python 3.10+ 和 [依赖列表](skills/branch-revival/requirements.txt)，FFmpeg 与 ffprobe。HLG 或 PQ 还需 zscale 和 tonemap。工作目录要能存放 283 张中间底片和分层渲染文件。
- 渲染端使用 **Blender 4.5 LTS**。默认选择 NVIDIA OptiX 或 CUDA，CPU 模式需明确指定。安装包不含 Blender、显卡或云额度。
- 可以全部在本机完成。使用自己的远程渲染端时，原视频可以留在本机，远端只需场景脚本与数值标定文件。随包脚本不登录、不申请或释放云卡。

手指挡住落点、手机剧烈摇晃、纸角长时间出画、强烈反光或大幅变焦都会增加返修。智能体需要实际审看原速小样，必要时修正追踪和手部遮罩。

### 它怎样把树枝放到桌上

1. **看懂动作**　从实拍选出连续片段，通过纸面矩形解算相机。智能体核对纸角和指缝，再用光流补齐运镜。植物的节奏随手势调整，原视频保持原速。
2. **生成几何**　场景脚本生成枝干、开裂树皮、木质断面、苔垫、蕨叶和新梢。叶簇沿树干收放、移动和折返，运动模糊与焦点跟着镜头变化。
3. **把光影合回去**　Cycles 分开输出透明主体和纸面投影。合成器在线性光空间处理接触阴影、反射和指尖遮挡，再匹配边缘清晰度和颗粒。
4. **先看再补帧**　先出五张关键帧和一段连续动作。相机、场景和渲染规格未改时，整片会复用已有帧。编码后检查规格并完整解码。

[智能体执行说明](skills/branch-revival/SKILL.md)　·　[定位和手势参数](skills/branch-revival/references/calibration.md)　·　[本机／云端执行和断点续渲](skills/branch-revival/references/production.md)

<details>
<summary>开发者自检</summary>

在仓库根目录、已有依赖的 Python 环境中运行以下命令。检查电影编码需要 FFmpeg。测试使用临时目录，不需要下载任何实拍。

```sh
python skills/branch-revival/scripts/revive.py doctor
python -m unittest discover -s tests -v
python tests/check_movie.py
```

单元测试覆盖定位、动作重定时、遮挡时的跟踪回退、续渲与输出保护。完整编码测试使用模拟的双通道数据，逐帧核对 283 帧的顺序。真实光影仍需通过 Cycles 小样验收。

</details>

## 许可

[MIT](LICENSE) · KyrieAI-Lab。本项目的场景脚本、制作流程和测试代码按 MIT 许可开源。Blender 和第三方依赖适用各自的许可。请使用自己拍摄或有权使用的素材。
