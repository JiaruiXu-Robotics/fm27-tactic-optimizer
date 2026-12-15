# FM27 多情境自动化战术寻优器 (FM27-Tactic-Optimizer)

面向 **Football Manager 27 (27.2.0)** 的自动化、可断点续跑、多进程原生引擎战术寻优程序。核心目标是借助双阶段（有球 / 无球）全空间搜寻，在 **低 CA 越级以弱胜强**、**实用四后卫**、**稳守反击**、**高压抢攻** 以及 **均势 / 强队破大巴 / 三档通吃** 等多种情境下，挖掘可直接在游戏内加载的 `.fmf` 最优战术配置。

- **实时寻优公开看板（GitHub Pages）**：https://eggy010813.github.io/fm27-tactic-optimizer/ （可在线实时查看最新榜单并一键下载 `.fmf` 战术包）
- **GitHub 开源仓库**：https://github.com/eggy010813/fm27-tactic-optimizer

---

## 合规声明

- 本开源仓库**仅包含纯 Python 寻优算法、测试与脱敏后的公开战报 / `.fmf` 战术文件**；
- **不包含**任何 Football Manager 27 游戏本体文件、`game_plugin.dll`、游戏资产包或第三方编译产物；
- 真实比赛模拟需用户在本机自备 **Steam 正版 Football Manager 27 (27.2.0)**，并按下方指南在本地接入开源 MIT 引擎桥接工具 [`lqf0624/fm-tactics-lab`](https://github.com/lqf0624/fm-tactics-lab)。

---

## 核心架构与功能

1. **三阶段进化 + 链式坐标精修（Marathon 无限马拉松）**
   - **Phase 1（海选与淘汰）**：内置 28 套差异化双阶段流派种子，经 24 场初筛 → 96 场复赛 → 240 场深测；
   - **Phase 2（MAP-Elites 多情境进化）**：在 4 个弱队生态位与 3 个跨强弱生态位上并行维护精英库，每代通过交叉、局部变异与大跨度随机移民持续探索新双阶段阵型；
   - **Phase 3（多轮配对坐标精修）**：轮流对榜首方案的心态、球队指令（TI）、单人位置与角色/个人指令（PI）做同随机种子配对赛（CRN Paired t-test），只有统计显著提升的变体才上位进入下一轮精修。
2. **标准弱队越级基准与 12 种 AI 对手池**
   - 标准化合成阵容严格控变量（主客场平衡 + 同一套全员模板 + 12 种从游戏内置战术解码的 AI 预设，覆盖 4-2-3-1、4-3-3、4-4-2、5-2-3、5-3-2 等主流阵型）。
3. **FM27 原版战术复杂度精确建模**
   - 完整实现球队/球员复杂度计算，自动过滤非法位置配比与冲突球队指令（TI/PI），导出的 `.fmf` 均通过原版序列化器往返校验。
4. **低占用后台护航**
   - 默认以 Windows `Idle`（低）进程优先级运行并自动继承给原生子进程；支持 `-Workers` 并发调节与 `-CooldownSeconds` 分批冷却；启动时自动关闭控制台 QuickEdit 模式防止鼠标误点冻结输出；支持随时 `Ctrl+C` 无损中断并用 `--resume` 断点续跑。
5. **GitHub Pages 实时看板 (`optimizer/publisher.py`)**
   - SQLite WAL 并发只读模式抓取最新进度，自动脱敏本机路径并原子刷新 `docs/index.html`、`docs/report.md` 及对应冠军 `.fmf`，支持单独窗口定时 `git push` 或由主程序周期联动同步。

---

## 本地运行环境准备（Windows）

1. 安装 **Steam** 并已购入下载正版 **Football Manager 27 (27.2.0)**（测试期间保持 Steam 在线，关闭 FM27 游戏主程序）。
2. 安装 **Python 3.12+**、**Git** 与 **Visual Studio 2022 Build Tools**（勾选“使用 C++ 的桌面开发”）。
3. 在仓库根目录创建 `vendor/` 并克隆配置开源桥接引擎 [`lqf0624/fm-tactics-lab`](https://github.com/lqf0624/fm-tactics-lab) 到 `vendor/fm-tactics-lab/`，创建其 `.venv` 并按上游指引编译生成本地原生 `FM27Simulator.exe`。
4. 验证本仓库核心单元测试（使用 `--game-root` 指向你的 Steam FM27 目录前可先跑单测）：
   ```powershell
   $env:PYTHONPATH = "."
   $env:PYTHONUTF8 = "1"
   .\vendor\fm-tactics-lab\.venv\Scripts\python.exe -m unittest discover -s .\tests -v
   ```

---

## 快速开始

### 1. 一键启动马拉松 + 自动网页同步（推荐）
默认以 2 核低优先级 + 8 秒分批冷却无损断点续跑，并自动联动后台每 15 分钟刷新并推送 GitHub Pages 公开看板（加 `-NoSync` 可关闭联动同步；按 `Ctrl+C` 同时安全停止）：
```powershell
.\run_marathon_watchdog.ps1
```

也可直接调用单次运行脚本（低优先级 + 冷却防过热，无上限随时 `Ctrl+C`）：
```powershell
.\run_optimizer.ps1 -Mode marathon -Workers 2 -Priority low -CooldownSeconds 8 -ReportIntervalMinutes 15 -RunName fm27_marathon
```

如电脑不在本机默认盘符安装 FM27，可通过 Python CLI 显式指定游戏目录：
```powershell
.\vendor\fm-tactics-lab\.venv\Scripts\python.exe -m optimizer.search `
  --mode marathon --workers 2 --priority low --cooldown-seconds 8 `
  --report-interval-minutes 15 --run-name fm27_marathon `
  --game-root "D:\SteamLibrary\steamapps\common\Football Manager 27"
```

### 2. 断点无损续跑
`.\run_marathon_watchdog.ps1` 会自动检测历史数据库并续跑；如需手动调用主脚本：
```powershell
.\run_optimizer.ps1 -Mode marathon -Workers 2 -Priority low -CooldownSeconds 8 -ReportIntervalMinutes 15 -Resume .\runs\fm27_marathon
```

### 3. 开启 GitHub Pages 实时公开看板
1. 在 GitHub 创建一个公开仓库并配置好本地 `origin` 远端与 `git config user.name` / `user.email`；
2. 在 GitHub 仓库页面打开 **Settings → Pages → Source: Deploy from a branch → Branch: `main` / `/docs` → Save**；
3. 使用上方的 `.\run_marathon_watchdog.ps1` 即默认每 15 分钟自动后台同步；如仅需单独运行同步工具，可在 PowerShell 运行并发只读同步（不打断正在跑的马拉松）：
   ```powershell
   .\sync_github_live.ps1 -RunDir .\runs\fm27_marathon -WatchMinutes 15
   ```
   或直接一步运行单次同步（不推送）：
   ```powershell
   .\sync_github_live.ps1 -RunDir .\runs\fm27_marathon -WatchMinutes 0 -NoPush
   ```
   也可以直接在启动主寻优器时加上 `-PublishDocs -GitPush`，每到导出节点自动同步并推送 `docs/`。

---

## 目录结构

- `optimizer/genome.py`：双阶段基因组编码、合法性修复、初始种子与变异/交叉/精修邻域生成
- `optimizer/complexity.py`：FM27 原版战术复杂度评分器
- `optimizer/scoring.py`：截断泊松 xPts、95% 置信区间与 CRN 配对 t 检验
- `optimizer/squads_and_opponents.py`：标准化三档合成阵容与 12 种内置 AI 对手提取
- `optimizer/archive.py`：SQLite WAL 持久化存储与 MAP-Elites 多情境榜单（支持并发 `read_only=True`）
- `optimizer/engine_bridge.py`：原生引擎批处理调度、Steam 在线检测与 `.fmf` 导出重试校验
- `optimizer/report.py`：Markdown 与独立深色 HTML 报告生成（含公开脱敏直播模式）
- `optimizer/publisher.py`：并发只读发布 `docs/index.html` 与 `docs/exports/*.fmf` 并支持 Git 自动推送
- `optimizer/search.py`：主寻优控制器与 CLI
- `tests/test_optimizer.py`：单元测试集

---

## License

[MIT](LICENSE)
