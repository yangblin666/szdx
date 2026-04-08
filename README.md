# 银行采购结果与合同一致性 AI 比对系统

基于 Streamlit + LangChain + Kimi 的智能合同比对工具。

## 功能特性

- 📄 支持 txt、docx 格式文档上传
- 🤖 AI 智能提取关键字段（供应商、金额、交付周期等）
- ⚡ 自动比对差异，标记风险等级
- 📊 可视化质检报告

## 在线演示

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](你的部署链接)

## 本地运行

```bash
pip install -r requirements.txt
streamlit run app.py
```

## 技术栈

- Streamlit - Web 界面
- LangChain - LLM 调用框架
- Kimi (Moonshot) - 大语言模型
- Pydantic - 数据校验

## 注意事项

- 请在 Streamlit Cloud 的 Secrets 中配置 API Key
- 支持切换为 OpenAI 或其他兼容 OpenAI 接口的模型
