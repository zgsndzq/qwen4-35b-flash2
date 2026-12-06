# mem — 记忆与图库

这里放两类东西，都在**第一轮**或**按话题命中时**自动进上下文，不用你手动贴图：

| 类型 | 是什么 | 何时进上下文 |
|---|---|---|
| **常驻约定** | 不与任何图同名的 `.md` / `.txt` | 第一轮注入，整个会话都在 |
| **图库** | 图片 + 同名 sidecar 标签 | 哪句话命中了，就那一轮带上 |

`/img PATH` 是第三类：只跟着你手打的那一条消息走，用完就没了。

## 图库怎么用（3D 的主路径）

每张参考图配一个**同名**标签文件，标签就是它的检索入口：

```
mem/scene/pelican.png          参考图
mem/scene/pelican.md           鹈鹕骑自行车 pelican riding a bicycle 街头
mem/scene/treehouse.png
mem/scene/treehouse.md         树屋 森林里的木头平台和梯子 treehouse
mem/scene/scene-convention.md  不与图同名 → 常驻约定，第一轮就进去
```

然后在 `llmchat3d.bat` 里正常说话：

```
你> 画3D的鹈鹕骑车
    [mem] pelican.png fits (0.43) - goes with this message     ← 自动挂图
你> 再搭一个树屋看看
    [mem] treehouse.png fits (0.18) - goes with this message   ← 换一张
你> 把刚才的树改密一点
                                                              ← 不挂图
```

规则：**一句最多命中一张**；分数不够就不带图，直接按文字生成；已经进过上下文的图
不会重复挂（否则每张每次白吃上千 token）。

## 命中率取决于标签怎么写

匹配用的是字符 bigram + 英文单词重叠（`memory.py` 里的 `score()`），所以：

- 写**物体和动作**，别写感想：`鹈鹕骑自行车 街头` 好，`很有趣的一张图` 没用。
- 用你实际会打的语言。中英混着写两头都能中：`树屋 treehouse`。
- 调好了用 `/mem find 你的说法` 看排名和分数，改标签比改代码快。
  门槛是 `memory.MEM_MIN_SCORE`（现 0.16）；`/mem pick all` 可退回"整架全注入"。

## 命令

```
/mem                  当前架子、模式、有什么、大概吃多少上下文
/mem 3                注入开关：0 关 / 1 只文本 / 2 只图片 / 3 都要
/mem use scene        换架子（mem/ 下的子目录，各是一套互不污染的图库）
/mem find 鹈鹕骑车      给图库打分排名，看会命中哪张
/mem pick one|all     一句一张，或整架全注入
/mem add ref.png      把文件复制进当前架子
/clear                清空上下文，下一轮重新注入常驻约定
```

默认值写在配置文件里（`config.3d.json` 用的是 `"mem": "3", "mem_scope": "scene", "mem_pick": "one"`），
命令行 `--mem` / `--mem-scope` / `--mem-pick` 覆盖它。默认 `mem = 0`，普通会话不多吃 token。

## 三条要注意的

- **常驻约定只在第一轮注入**，付一次 prefill，之后靠 prompt cache。中途增删文件会改变
  前缀，当轮会全量重算——不是 bug，是缓存的代价。
- **图片吃上下文窗口**。`--image-min-tokens` 下限 1024，高分辨率远不止；跑完看
  `[speed] prefill N tok` 才是真实数字。8 GB 卡上开视觉前先把 `llmserver3d.bat` 的
  `CTX` 降到 32768。
- **服务端必须有 projector**，否则带图请求会被拒。`llmserver3d.bat` 在
  `weights\mmproj-Qwen3.5-4B-BF16.gguf` 存在时自动挂上。

本 `README.md` 不会被注入（扫描时排除），往里写说明不用担心污染上下文。

## 想做更准的命中（未实现）

仓里有 `models\embeddinggemma-2\embeddinggemma-2-Q8_0.gguf`（271M，输出 768 维，
mean pooling），`llama.dll` 认 `gemma-embedding` 架构，conversion 里也有
`EmbeddingGemma2Model`，所以**给标签做语义向量索引**是可行的：起一个 `--embeddings`
服务，入库时把 sidecar 编码成向量缓存起来，命中改成 cosine 排序。这样"骑车的大鸟"
也能命中鹈鹕图。但那个 gguf **不含视觉塔**（没有 `clip.*` 键），拿图片本身算向量做不到
——真要走这条路，得另外下图文双塔模型。眼下的字符匹配对"物体名 + 动作"已经够用。

## 不进 Git

记忆和图库是个人的：换人、换模型、换任务都该换。`src\.gitignore` 里已排除本目录。
