# Claw Code

> 面向多模型、多 Provider、本地工具执行的 Rust AI Coding Agent Harness。

本仓库是基于 [`ultraworkers/claw-code`](https://github.com/ultraworkers/claw-code) 深入学习和改造的本地版本，核心实现位于 [`rust/`](./rust)。项目目标不是简单复制 Claude Code 的外观，而是把 provider 适配、工具调用、权限控制、会话持久化、MCP/插件生命周期、自动化事件流等能力拆成可理解、可测试、可扩展的 Rust 实现。

当前工作重点已经从“能运行一个 CLI”推进到“让它成为可被自动化系统稳定驱动的 coding harness”：多模型路由更清晰，OpenAI-compatible 兼容性更强，Windows 下验证链路更稳定，事件、状态和恢复逻辑更适合 claw/worker 编排场景。

## 项目定位

Claw Code 是一个 Rust 编写的 AI 编程代理运行时，提供：

- 交互式 REPL 和一次性 prompt 执行
- Anthropic 与 OpenAI-compatible Provider 访问
- Bash / Read / Write / Edit / Grep / Glob / WebFetch / WebSearch 等工具调用
- 权限模式、工具 allowlist、会话恢复和本地配置
- Slash commands、skills、agents、MCP、plugins 等扩展面
- 面向自动化的 JSON 输出、doctor/status/sandbox 诊断
- 可测试的 mock parity harness，用于稳定复现模型/工具边界行为

## 与上游的关系

- 上游来源：[`ultraworkers/claw-code`](https://github.com/ultraworkers/claw-code)
- 本地重点：研究和增强 Rust 版 agent harness 的 provider/runtime/tooling 架构
- 当前主实现：[`rust/`](./rust)
- 顶层 `src/`、`tests/` 更偏参考/辅助，不是主要运行入口

本仓库不隶属于 Anthropic，也不声称拥有 Claude Code 官方实现。

## 我们做过的更新与优化

相比原始仓库/早期状态，本地版本重点补强了以下方向。

### 1. 多 Provider 适配层增强

Provider 适配逻辑集中在：

```text
rust/crates/api/src/providers/
```

已经整理和增强的能力包括：

- Provider 元数据集中化到 preset 层
- 支持 Anthropic、OpenAI-compatible、xAI、DashScope、DeepSeek、MiniMax、Moonshot AI、自定义 OpenAI Responses 等 Provider 形态
- 通过 provider preset 管理：
  - provider id
  - display name
  - provider kind
  - API format
  - credential env var
  - base URL env var
  - default base URL
  - optional default model
- CLI 支持只读 Provider 查看：
  - `claw providers`
  - `claw providers list`
  - `claw providers <id>`
  - `claw provider show <id>`
  - `--output-format json`

### 2. Provider 激活与本地配置写入

增加了安全的 provider activation 流程：

```bash
claw provider activate <provider-id> --model <model> --dry-run
claw provider activate <provider-id> --model <model>
```

设计原则：

- 先支持 dry-run，明确展示将要写入什么
- 不打印 secret 值，只报告 credential 是否存在
- 写入目标为 `.claw/settings.local.json`
- 写入模式只修改顶层 `model`，保留已有本地配置
- 通过现有 provider preset 验证 provider/model 路由关系

### 3. OpenAI-compatible / GPT-5.x 兼容性优化

重点增强了：

```text
rust/crates/api/src/providers/openai_compat.rs
```

已经处理的兼容问题包括：

- GPT-5.x / Responses API 风格模型的输出 token 预算处理
- OpenAI-compatible Chat Completions 与 Responses API 的 streaming / non-streaming 转换
- provider-specific reasoning 字段归一化：
  - `reasoning_content`
  - `reasoning`
  - `thinking_blocks`
- 将这些 reasoning/thinking 内容转换为 Anthropic-style thinking blocks
- streaming 时在 tool-use block 前正确关闭 thinking/text block，避免内容块重叠
- 强制 `/responses` endpoint routing 与 provider prefix stripping 的边界测试

### 4. Kimi / DashScope 等模型兼容修复

针对 Kimi 系列模型补充了兼容逻辑和测试：

- 检测 `kimi-*` / `dashscope/kimi-*` 等模型
- 对 Kimi 模型排除会触发 400 Bad Request 的 `is_error` 字段
- 对非 Kimi 模型保留正常 tool result 字段
- 增加模型兼容文档：[`docs/MODEL_COMPATIBILITY.md`](./docs/MODEL_COMPATIBILITY.md)

### 5. 请求构建性能优化

对 OpenAI-compatible request building 做了局部性能优化：

- `flatten_tool_result_content` 避免中间 `Vec<String>`
- 预估并预分配 `String` 容量
- 直接 push 内容，减少序列化路径中的临时分配
- 增加 criterion benchmark，覆盖：
  - tool result flatten
  - message translation
  - request building
  - reasoning model detection

相关位置：

```text
rust/crates/api/benches/request_building.rs
rust/crates/api/src/providers/openai_compat.rs
```

### 6. Windows 原生验证与测试清理

针对 Windows 本地开发做过一轮清理：

- 测试不再依赖 `sh` 一定存在
- 路径断言统一处理 Windows 分隔符
- bash 测试命令按平台分支
- `trustedRoots` 测试改为序列化 JSON，避免原始 Windows 路径插值问题
- 本地曾完成：
  - `cargo fmt --check`
  - `cargo clippy --workspace --all-targets -- -D warnings`
  - `cargo test --workspace`

### 7. Clawable runtime 方向

项目路线从人类终端优先，逐步转向可被自动化系统驱动的 “clawable harness”。核心目标见 [`ROADMAP.md`](./ROADMAP.md)：

- worker lifecycle 状态显式化
- prompt acceptance / startup failure 可观测
- typed lane events 替代日志 scraping
- branch freshness / stale branch 检查
- recovery recipes 与 recovery ledger
- policy engine 支持自动恢复、升级、合并等动作
- Plugin / MCP lifecycle 健康状态可分类
- task packet 带 scope / worktree 等结构化信息

## 快速开始

> **注意：不要使用 `cargo install claw-code`。** crates.io 上的 `claw-code` 是过期 stub，不会安装本仓库的 `claw`。本仓库建议从源码构建。

### 1. 克隆并构建

```bash
git clone https://github.com/ThySummer14/WCODE.git
cd WCODE/rust
cargo build --workspace
```

如果你是在本地当前目录：

```bash
cd "E:/ai project/codex/Claude code/claw-code/rust"
cargo build --workspace
```

### 2. 配置认证

Anthropic API Key：

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
```

PowerShell：

```powershell
$env:ANTHROPIC_API_KEY = "sk-ant-..."
```

Anthropic-compatible proxy / bearer token：

```bash
export ANTHROPIC_BASE_URL="https://your-proxy.example.com"
export ANTHROPIC_AUTH_TOKEN="your-token"
```

OpenAI-compatible provider：

```bash
export OPENAI_BASE_URL="https://your-openai-compatible-endpoint/v1"
export OPENAI_API_KEY="your-token"
```

### 3. 运行 doctor

```bash
cd rust
./target/debug/claw doctor
```

Windows PowerShell：

```powershell
cd rust
.\target\debug\claw.exe doctor
```

### 4. 执行一次 prompt

```bash
./target/debug/claw prompt "say hello"
```

Windows PowerShell：

```powershell
.\target\debug\claw.exe prompt "say hello"
```

### 5. 启动交互式 REPL

```bash
./target/debug/claw
```

REPL 中可以使用：

```text
/doctor
/status
/sandbox
/providers
/mcp
/skills
/agents
/plugin
```

## 常用命令

### 查看帮助

```bash
cd rust
cargo run -p rusty-claude-cli -- --help
```

### 查看 Provider

```bash
./target/debug/claw providers
./target/debug/claw provider show openai
./target/debug/claw provider show openai --output-format json
```

### 激活 Provider

```bash
./target/debug/claw provider activate openai --model openai/gpt-4.1-mini --dry-run
./target/debug/claw provider activate openai --model openai/gpt-4.1-mini
```

### 使用模型前缀路由

```bash
./target/debug/claw --model openai/gpt-4.1-mini prompt "explain this repo"
./target/debug/claw --model xai/grok-3 prompt "review this diff"
./target/debug/claw --model qwen/qwen-max prompt "summarize this file"
./target/debug/claw --model deepseek/deepseek-chat prompt "find likely bugs"
./target/debug/claw --model moonshot/moonshot-v1-8k prompt "write a changelog"
```

### JSON 输出

```bash
./target/debug/claw doctor --output-format json
./target/debug/claw providers --output-format json
./target/debug/claw prompt "status" --output-format json
```

### 初始化项目

```bash
./target/debug/claw init
./target/debug/claw init --output-format json
```

`init` 会创建或更新 `.claw` 配置、`.claw.json`、`.gitignore` 片段和 `CLAUDE.md` 项目指导文件。

## 模型与 Provider 说明

### Anthropic

```bash
export ANTHROPIC_API_KEY="sk-ant-..."
./target/debug/claw --model claude-sonnet-4-6 prompt "hello"
```

### OpenAI-compatible

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8000/v1"
export OPENAI_API_KEY="local-dev-token"
./target/debug/claw --model openai/gpt-4.1-mini prompt "hello"
```

### DashScope / Qwen

```bash
export DASHSCOPE_API_KEY="..."
./target/debug/claw --model qwen/qwen-max prompt "hello"
```

### xAI

```bash
export XAI_API_KEY="..."
./target/debug/claw --model xai/grok-3 prompt "hello"
```

### DeepSeek

```bash
export DEEPSEEK_API_KEY="..."
./target/debug/claw --model deepseek/deepseek-chat prompt "hello"
```

不同 provider 的详细兼容说明见：[`docs/MODEL_COMPATIBILITY.md`](./docs/MODEL_COMPATIBILITY.md)。

## Rust Workspace 结构

```text
rust/
├── Cargo.toml
├── crates/
│   ├── api/                    # Provider clients, streaming, request/response conversion
│   ├── commands/               # Slash command registry and help rendering
│   ├── compat-harness/         # Compatibility / manifest extraction helpers
│   ├── mock-anthropic-service/ # Deterministic mock Anthropic-compatible service
│   ├── plugins/                # Plugin metadata and lifecycle surfaces
│   ├── runtime/                # Session, config, permissions, MCP, tools runtime
│   ├── rusty-claude-cli/       # Main CLI binary: claw
│   ├── telemetry/              # Trace and usage telemetry types
│   └── tools/                  # Built-in tools and tool discovery
```

## 测试与验证

建议在修改 Rust 代码后至少运行：

```bash
cd rust
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

针对 provider/API 层修改，可以先跑更窄的验证：

```bash
cd rust
cargo fmt -p api -- --check
cargo clippy -p api --all-targets -- -D warnings
cargo test -p api
```

针对 CLI 修改：

```bash
cd rust
cargo fmt -p rusty-claude-cli -- --check
cargo clippy -p rusty-claude-cli --all-targets -- -D warnings
cargo test -p rusty-claude-cli
```

## 文档索引

- [`USAGE.md`](./USAGE.md) — 任务导向的使用说明
- [`rust/README.md`](./rust/README.md) — Rust workspace 与 crate 说明
- [`docs/MODEL_COMPATIBILITY.md`](./docs/MODEL_COMPATIBILITY.md) — 模型/provider 兼容性
- [`PARITY.md`](./PARITY.md) — Rust port parity 状态
- [`ROADMAP.md`](./ROADMAP.md) — clawable harness 路线图
- [`PHILOSOPHY.md`](./PHILOSOPHY.md) — 项目理念
- [`PROJECT_MEMORY.md`](./PROJECT_MEMORY.md) — 本地项目上下文与阶段记录
- [`progress.txt`](./progress.txt) — 迭代完成记录

## 注意事项

- 本项目需要 API key 或兼容代理 token；Claude 订阅登录不是认证方式。
- 不要把真实 key 写入仓库文件。
- `ANTHROPIC_API_KEY` 与 `ANTHROPIC_AUTH_TOKEN` 不是同一种认证方式，放错会导致 401。
- 使用 OpenAI-compatible provider 时，请确认模型前缀和对应环境变量匹配。
- Windows 下建议优先使用 PowerShell；Git Bash / WSL 也可用。
- `cargo install claw-code` 安装的是错误的过期 stub，不是本项目。

## License / Disclaimer

- 本仓库基于公开 Rust rewrite 项目学习和改造。
- 本仓库不隶属于 Anthropic，也不由 Anthropic 维护或背书。
- 使用第三方 provider、代理或模型时，请遵守对应服务条款。
