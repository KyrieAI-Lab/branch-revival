![枯木逢春 · 苔藓与蕨叶沿着枝条展开的示意图](docs/branch.svg)

# 枯木逢春

用一段桌面视频，让枯枝随你的手势复苏。

两指虚捏，从画外进来，放下一根枯枝。再伸手轻轻一握，嫩叶从落点冒出来，沿着枝条跑到另一端，停一停，再慢慢折返。

**[下载豆包工作版 v1.2.0](https://github.com/KyrieAI-Lab/branch-revival/raw/refs/heads/main/downloads/branch-revival-cycles.zip)**　·　[下载 Codex 版](https://github.com/KyrieAI-Lab/branch-revival/raw/refs/heads/main/downloads/branch-revival.zip)　·　[校验值](downloads/SHA256SUMS.txt)

## 豆包工作版

将 `branch-revival-cycles.zip` 直接导入豆包工作，无需解压。确认能运行 Python 和 Blender，上传一段横屏实拍，发下面这句话。

> 用「枯木逢春 · Blender 实渲」把这段实拍做成同款，保留我的手势和运镜，先放稳枯枝，等我第二次伸手收指再长出绿叶，让叶簇沿树枝躲开再折返，只给我约十秒的纯展示视频。

## 怎么拍

手机横拍 **10～12 秒**，一镜到底。拍纸面、桌垫、硬皮书或有纹理的桌面都可以。空手做动作就行。

| 镜头 | 动作 |
| --- | --- |
| 入画 | 先留半秒空桌。拇指和食指虚捏，从画外进入。 |
| 放下 | 在桌面轻轻点一下，松开两指，收回手。让落点完整露出来。 |
| 唤醒 | 掌心朝上再次伸向落点，张开手指，轻轻收拢后退出画面。 |
| 看它生长 | 镜头跟着落点缓缓绕拍，再带回来，最后停稳一秒。固定机位也可以。 |

让桌沿、桌垫边缘或桌面纹理尽量留在画面里，避开镜面反光。动作按自己的节奏做，无需对秒。

## 画面效果

- **跟手落枝**　识别左右手和指缝位置，处理手指遮挡、枝条落点和接触阴影。
- **手势触发生长**　收指后，苔藓、蕨叶和新梢依次展开。叶簇沿枝躲闪、停顿、折返。
- **保留原镜头**　跟踪承载面和运镜，用 Blender 生成三维枝叶，Cycles 逐帧渲染并合回实拍。

默认输出约 **9.43 秒**的 1080p 横屏 MP4，30 fps，无声、无字幕、无水印。

## Codex 版

适合先审看关键帧和动作小样，再微调落点与生长节奏。把这条安装指令发给 Codex。

```text
请用 $skill-installer 安装 https://github.com/KyrieAI-Lab/branch-revival/tree/main/skills/branch-revival
```

也可以解压 [Codex 版 ZIP](https://github.com/KyrieAI-Lab/branch-revival/raw/refs/heads/main/downloads/branch-revival.zip)，将其中的 `branch-revival` 文件夹放进 `$CODEX_HOME/skills/`。在新对话里上传实拍，输入「请用 $branch-revival 做枯木逢春，先看落枝和躲闪小样」。

[豆包工作版使用说明](skills/branch-revival-cycles/SKILL.md)　·　[Codex 版使用说明](skills/branch-revival/SKILL.md)　·　[MIT 许可](LICENSE)
