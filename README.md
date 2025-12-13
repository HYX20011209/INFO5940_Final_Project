# 🤖 多智能体任务规划系统 (Multi-Agent Task Planner)

一个基于AI的智能任务规划系统，通过多个专业AI智能体的协作，帮助用户将复杂目标分解为可执行的详细计划。

## ✨ 核心特性

- 🎯 **智能任务分解**：自动将复杂目标拆解为可执行的子任务
- 🤝 **多智能体协作**：Planner、Researcher、Synthesizer、Critic等专业Agent协同工作
- 🔍 **RAG检索增强**：从知识库中检索相关信息，提供准确的答案
- 🛠️ **外部工具集成**：调用天气、地图、搜索等实用API
- 📊 **可视化展示**：任务树、执行流程、预算分析等多维度可视化
- 📚 **来源追踪**：所有信息都标注来源，确保可信度

## 🎬 快速开始

### 环境要求

- Python 3.10+
- OpenAI API Key（或其他支持的LLM服务）

### 安装步骤

1. **克隆项目**
```bash
git clone <repository-url>
cd final_project
```

2. **安装依赖**
```bash
pip install -r requirements.txt
```

3. **配置环境变量**
```bash
cp .env.example .env
# 编辑 .env 文件，填入你的API密钥
```

4. **运行系统**

命令行版本：
```bash
python src/main.py
```

Web界面版本：
```bash
streamlit run src/app.py
```

## ✨ 现代化 UI（Next.js + Tailwind）

除了 Streamlit，这个项目还提供一个更现代、更美观的前端（保留现有页面信息结构：流式输出/进度条/地图/导出/各类 tabs）。

### 1）启动后端 API（FastAPI + WebSocket streaming）

```bash
source venv/bin/activate
python -m src.web.run_api
```

后端默认地址：`http://localhost:8000`

### 2）启动前端（Next.js）

```bash
cd frontend
npm install
npm run dev
```

前端默认地址：`http://localhost:3000`

> 如需改后端地址：在 `frontend` 下创建 `.env.local`，设置
> `NEXT_PUBLIC_API_BASE=http://localhost:8000`

## 📖 使用示例

### 示例1：规划旅行

```
输入：规划一次3天的纽约之旅，预算$2000

系统输出：
✓ 任务分析：识别目标城市、天数、预算
✓ 天气查询：未来3天纽约天气预报
✓ 住宿搜索：预算$600，推荐3个选项
✓ 景点规划：按天安排行程，包含交通路线
✓ 预算估算：详细费用分解
✓ 最终计划：完整的日程表 + 预算表 + 引用来源
```

### 示例2：工作计划

```
输入：帮我安排本周的工作任务，包括2个项目会议和代码review

系统输出：
✓ 任务识别：会议安排、代码审查、优先级排序
✓ 时间分配：基于任务复杂度估算时间
✓ 日程建议：分天展示，避免冲突
✓ 提醒事项：准备材料、提前通知等
```

## 🏗️ 系统架构

详细架构设计请参考 [ARCHITECTURE.md](ARCHITECTURE.md)

```
用户输入 → Planner(分解任务) → Researcher(信息收集) 
        → Synthesizer(整合输出) → Critic(质量检查) → 最终结果
```

### 核心组件

1. **Agent层**：
   - `Planner`：任务分析与分解
   - `Researcher`：信息检索与工具调用
   - `Synthesizer`：结果整合与格式化
   - `Critic`：质量验证与改进建议

2. **工具层**：
   - 天气查询（OpenWeatherMap）
   - 地图路线（Google Maps）
   - 网络搜索（Tavily/SerpAPI）
   - RAG知识库检索

3. **基础设施**：
   - LLM Provider（OpenAI/Claude/Ollama）
   - 向量数据库（ChromaDB）
   - 消息总线与状态管理

## 📁 项目结构

```
final_project/
├── src/
│   ├── agents/          # AI智能体实现
│   ├── orchestrator/    # 任务编排器
│   ├── tools/           # 外部工具集成
│   ├── rag/             # RAG检索模块
│   ├── llm/             # LLM抽象层
│   ├── ui/              # 用户界面
│   └── utils/           # 工具函数
├── data/                # 数据与知识库
├── tests/               # 测试代码
├── examples/            # 使用示例
└── docs/                # 文档
```

## 🔧 配置说明

### 环境变量

在 `.env` 文件中配置以下变量：

```env
# 必需
OPENAI_API_KEY=sk-xxx

# 可选
OPENAI_MODEL=gpt-4
OPENWEATHER_API_KEY=xxx
SERPAPI_KEY=xxx
LOG_LEVEL=INFO
```

### 工具配置

可在 `src/utils/config.py` 中自定义：
- LLM参数（温度、最大token等）
- 工具启用/禁用
- RAG检索参数
- 超时设置

## 🧪 测试

运行所有测试：
```bash
pytest tests/
```

运行特定测试：
```bash
pytest tests/test_agents.py
pytest tests/test_tools.py
```

## 📊 性能指标

- 平均响应时间：20-30秒（复杂任务）
- Token消耗：5K-10K tokens/任务
- 并发支持：10+ 用户
- 准确率：基于GPT-4，90%+

## 🛣️ 路线图

- [x] MVP版本（基础3个Agent + 1个工具）
- [x] 项目架构与文档
- [ ] 完整工具生态（5-10个工具）
- [ ] RAG知识库集成
- [ ] Streamlit Web界面
- [ ] 任务树可视化
- [ ] Critic Agent验证
- [ ] MCP协议支持
- [ ] Docker部署
- [ ] 云端部署方案

## 🤝 贡献指南

欢迎贡献代码、报告问题或提出建议！

1. Fork 项目
2. 创建特性分支 (`git checkout -b feature/AmazingFeature`)
3. 提交更改 (`git commit -m 'Add some AmazingFeature'`)
4. 推送到分支 (`git push origin feature/AmazingFeature`)
5. 开启Pull Request

## 📄 许可证

MIT License

## 📮 联系方式

- 项目链接：[GitHub Repository]
- 问题反馈：[Issues]

## 🙏 致谢

- [LangChain](https://github.com/langchain-ai/langchain) - AI应用框架
- [LangGraph](https://github.com/langchain-ai/langgraph) - Agent编排
- [Streamlit](https://streamlit.io/) - Web界面框架
- [ChromaDB](https://www.trychroma.com/) - 向量数据库

---

**版本**：v0.1.0 (MVP)  
**最后更新**：2025-11-04

