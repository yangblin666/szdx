# -*- coding: utf-8 -*-
"""
银行采购结果与合同一致性 AI 比对系统
=====================================
演示版 MVP - Streamlit 应用

【运行前请安装依赖】
pip install streamlit langchain langchain-core langchain-openai pydantic python-docx

【启动命令】
streamlit run app.py

支持模型: OpenAI, Kimi(Moonshot), 本地部署模型等
作者: AI 商业化落地架构师
日期: 2026-04-08
"""

import json
import os
from dataclasses import dataclass
from typing import Optional
from datetime import datetime

import streamlit as st
from docx import Document
from langchain_core.output_parsers import PydanticOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field


# ============================================
# 第一部分: Pydantic 数据模型定义
# ============================================

class ContractInfo(BaseModel):
    """
    合同信息结构化的 Pydantic 模型
    用于强制 LLM 输出符合预期的 JSON 格式
    """
    供应商名称: str = Field(
        default="",
        description="供应商/乙方的完整公司名称",
        examples=["北京XX科技有限公司", "上海YY软件股份有限公司"]
    )
    项目名称: str = Field(
        default="",
        description="采购项目的完整名称",
        examples=["核心系统升级改造项目", "数据中心硬件采购"]
    )
    总金额: str = Field(
        default="",
        description="合同或采购通知中的总金额，保留原始货币单位",
        examples=["￥1,500,000.00", "500万元"]
    )
    交付周期: str = Field(
        default="",
        description="项目交付的时间周期描述",
        examples=["自合同签订之日起90天", "6个月"]
    )
    违约金比例: str = Field(
        default="",
        description="合同中的违约金或赔偿条款比例描述",
        examples=["合同总额的10%", "每日千分之一"]
    )

    class Config:
        """Pydantic 配置类"""
        # 允许模型从属性创建（用于 LangChain 解析）
        from_attributes = True


@dataclass
class ComparisonResult:
    """
    字段比对结果的数据类
    用于存储单个字段的比对状态
    """
    field_name: str           # 字段名称
    value_a: str             # 文档A中的值
    value_b: str             # 文档B中的值
    is_match: bool           # 是否一致
    risk_level: str          # 风险等级: "低风险" | "高风险"


# ============================================
# 第二部分: 文档处理函数
# ============================================

def read_uploaded_file(uploaded_file) -> str:
    """
    读取上传的文件内容
    支持 txt 和 docx 格式

    Args:
        uploaded_file: Streamlit 上传的文件对象

    Returns:
        str: 文件文本内容
    """
    if uploaded_file is None:
        return ""

    # 获取文件后缀名
    file_extension = uploaded_file.name.split(".")[-1].lower()

    try:
        if file_extension == "txt":
            # 读取文本文件，尝试多种编码
            content = uploaded_file.read()
            for encoding in ["utf-8", "gbk", "gb2312", "utf-16"]:
                try:
                    return content.decode(encoding)
                except UnicodeDecodeError:
                    continue
            return content.decode("utf-8", errors="ignore")

        elif file_extension == "docx":
            # 读取 Word 文档
            doc = Document(uploaded_file)
            # 提取所有段落的文本
            text = "\n".join([paragraph.text for paragraph in doc.paragraphs])
            return text

        else:
            return f"[不支持的文件格式: {file_extension}]"

    except Exception as e:
        return f"[文件读取错误: {str(e)}]"


def process_scanned_image_with_cv(image_bytes: bytes) -> str:
    """
    【计算机视觉预留接口 - 待实现】
    ======================================================
    该函数用于处理扫描件/图片版文档，接入 OpenCV + OCR 流程

    【后续接入步骤】:
    1. 图像预处理 (OpenCV):
       - cv2.imdecode() 读取图像
       - cv2.cvtColor() 灰度化
       - cv2.adaptiveThreshold() 自适应二值化
       - cv2.dilate()/cv2.erode() 去噪
       - cv2.findContours() 检测文本区域
       - cv2.getPerspectiveTransform() 透视校正

    2. OCR 文字识别:
       - 方案A: 使用 pytesseract (开源，适合简单场景)
         import pytesseract
         text = pytesseract.image_to_string(image, lang='chi_sim+eng')

       - 方案B: 使用 PaddleOCR (中文效果好)
         from paddleocr import PaddleOCR
         ocr = PaddleOCR(use_angle_cls=True, lang='ch')
         result = ocr.ocr(image_path, cls=True)

       - 方案C: 使用商业 OCR API (如百度/腾讯/阿里)

    3. 版面分析 (可选):
       - 使用 LayoutLM 或 PP-Structure 解析表格结构

    Args:
        image_bytes: 图片文件的二进制数据

    Returns:
        str: 识别出的文本内容
    ======================================================
    """
    # TODO: 接入实际的 CV/OCR 流程
    # 当前返回空字符串，表示尚未实现
    raise NotImplementedError(
        "扫描件处理功能尚未接入。请使用电子文档(txt/docx)进行演示。"
    )


# ============================================
# 第三部分: LangChain 信息提取核心逻辑
# ============================================

def create_extraction_chain(api_key: str, base_url: str, model_name: str):
    """
    创建 LangChain 信息提取链 (支持 OpenAI / Kimi / 自定义)

    原理说明:
    ---------
    LangChain 是一种 LLM 应用开发框架，通过"链式"组合不同的组件。
    本函数创建的链包含以下步骤:
    1. PromptTemplate: 定义发送给 LLM 的提示词模板
    2. ChatOpenAI: 调用大语言模型 (GPT-3.5/4/Kimi等)
    3. PydanticOutputParser: 将 LLM 的输出解析为结构化对象

    支持的模型配置:
    - OpenAI: base_url="https://api.openai.com/v1", model="gpt-3.5-turbo"
    - Kimi: base_url="https://api.moonshot.cn/v1", model="moonshot-v1-8k"
    - 本地模型: base_url="http://localhost:8000/v1", model="your-model-name"

    Args:
        api_key: API 密钥
        base_url: API 基础 URL
        model_name: 模型名称

    Returns:
        可执行的信息提取链
    """

    # 第一步: 创建输出解析器
    # PydanticOutputParser 会自动生成格式说明，并验证 LLM 输出
    parser = PydanticOutputParser(pydantic_object=ContractInfo)

    # 第二步: 定义提示词模板
    # template: 主模板，包含指令和待填充的变量
    # input_variables: 需要从外部传入的变量名
    # partial_variables: 预填充的变量（这里是格式说明）
    template = """
你是一位专业的银行合规审查专家，擅长从采购文档中提取关键信息。

请仔细阅读以下文档内容，并提取指定的字段信息。

【文档内容】:
{document_content}

【提取要求】:
1. 供应商名称: 提取完整的公司注册名称
2. 项目名称: 提取采购项目的完整名称
3. 总金额: 提取金额数字，保留原始格式和货币单位
4. 交付周期: 提取项目完成的时间要求
5. 违约金比例: 提取违约赔偿相关条款

【重要规则】:
- 如果某个字段在文档中未找到，返回空字符串 ""
- 保持原始文本中的数字和金额格式
- 不要添加任何解释，只返回 JSON 格式数据

{format_instructions}
"""

    prompt = ChatPromptTemplate.from_template(
        template=template,
        partial_variables={"format_instructions": parser.get_format_instructions()}
    )

    # 第三步: 初始化 LLM 模型
    # ChatOpenAI 兼容 OpenAI API 标准格式，也适用于 Kimi 等国产模型
    # model: 使用的模型名称
    # temperature: 温度参数，0 表示最确定性输出，越高越随机
    # api_key: API 认证密钥
    # base_url: API 端点地址，可自定义以接入不同厂商
    llm = ChatOpenAI(
        model=model_name,
        temperature=0,  # 信息提取任务需要确定性，设为0
        api_key=api_key,
        base_url=base_url,  # 接入不同厂商的API端点
    )

    # 第四步: 组装链
    # 使用管道操作符 | 连接各组件，形成处理流程:
    # 输入数据 -> prompt 格式化 -> LLM 处理 -> 解析输出
    chain = prompt | llm | parser

    return chain


def clean_text_for_api(text: str) -> str:
    """
    清理文本以适配 API 调用
    处理 Unicode 特殊字符，避免编码错误

    Args:
        text: 原始文本

    Returns:
        str: 清理后的文本
    """
    # 替换常见 Unicode 特殊字符
    replacements = {
        '\xa0': ' ',      # 不间断空格 -> 普通空格
        '\u3000': ' ',    # 全角空格 -> 普通空格
        '\r\n': '\n',     # Windows换行 -> Unix换行
        '\r': '\n',       # Mac换行 -> Unix换行
        '\u200b': '',     # 零宽空格 -> 删除
        '\u200c': '',     # 零宽非连接符 -> 删除
        '\u200d': '',     # 零宽连接符 -> 删除
        '\ufeff': '',     # BOM头 -> 删除
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    # 确保文本是有效的 UTF-8
    # 先编码再解码，丢弃无法编码的字符
    text = text.encode('utf-8', errors='ignore').decode('utf-8')

    return text


def extract_document_info(document_text: str, extraction_chain) -> ContractInfo:
    """
    使用 LangChain 链提取文档信息

    Args:
        document_text: 文档文本内容
        extraction_chain: 创建好的提取链

    Returns:
        ContractInfo: 结构化提取结果
    """
    try:
        # 清理文本，处理 Unicode 编码问题
        cleaned_text = clean_text_for_api(document_text)

        # 执行链: 传入参数，获取解析后的结果
        # 这里的 invoke 是 LangChain 的标准调用方法
        result = extraction_chain.invoke({
            "document_content": cleaned_text[:8000]  # 限制长度，避免超出模型上下文
        })
        return result
    except Exception as e:
        # 异常处理: 返回空对象并记录错误
        st.error(f"信息提取失败: {str(e)}")
        return ContractInfo()


# ============================================
# 第四部分: 比对逻辑
# ============================================

def compare_contracts(
    info_a: ContractInfo,
    info_b: ContractInfo
) -> list[ComparisonResult]:
    """
    比对两份文档提取出的信息

    比对策略:
    ---------
    1. 字段级精确匹配（忽略大小写和空白字符）
    2. 针对金额字段，尝试提取数字进行数值比较
    3. 根据字段重要性分配风险等级

    Args:
        info_a: 文档A提取的信息
        info_b: 文档B提取的信息

    Returns:
        list[ComparisonResult]: 各字段的比对结果列表
    """
    results = []

    # 定义字段映射和风险等级
    # 格式: (字段名, 显示名称, 风险等级)
    fields = [
        ("供应商名称", "供应商名称", "高风险"),
        ("项目名称", "项目名称", "高风险"),
        ("总金额", "总金额", "高风险"),
        ("交付周期", "交付周期", "中风险"),
        ("违约金比例", "违约金比例", "中风险"),
    ]

    for field_name, display_name, risk_level in fields:
        # 获取字段值
        value_a = getattr(info_a, field_name, "") or ""
        value_b = getattr(info_b, field_name, "") or ""

        # 标准化处理: 去除首尾空白、统一大小写
        normalized_a = value_a.strip().lower().replace(" ", "").replace("　", "")
        normalized_b = value_b.strip().lower().replace(" ", "").replace("　", "")

        # 判断是否一致
        is_match = normalized_a == normalized_b and normalized_a != ""

        # 特殊处理: 金额字段尝试数值比较
        if field_name == "总金额" and not is_match:
            is_match = compare_amounts(value_a, value_b)

        results.append(ComparisonResult(
            field_name=display_name,
            value_a=value_a,
            value_b=value_b,
            is_match=is_match,
            risk_level="低风险" if is_match else risk_level
        ))

    return results


def compare_amounts(amount_a: str, amount_b: str) -> bool:
    """
    智能金额比对函数
    尝试从字符串中提取数字进行比较

    Args:
        amount_a: 金额A的字符串表示
        amount_b: 金额B的字符串表示

    Returns:
        bool: 金额是否一致
    """
    import re

    def extract_number(s: str) -> Optional[float]:
        """从字符串中提取第一个数字"""
        # 匹配数字，支持千分位逗号
        pattern = r'[\d,]+(?:\.\d+)?'
        match = re.search(pattern, s)
        if match:
            try:
                return float(match.group().replace(",", ""))
            except ValueError:
                return None
        return None

    num_a = extract_number(amount_a)
    num_b = extract_number(amount_b)

    if num_a is not None and num_b is not None:
        return abs(num_a - num_b) < 0.01  # 允许0.01的浮点误差

    return False


# ============================================
# 第五部分: Streamlit UI 界面
# ============================================

def get_api_config():
    """
    获取 API 配置
    优先级: Streamlit Secrets > Session State > 用户输入
    """
    # 首先检查 Streamlit Secrets（云端部署时使用）
    try:
        if "api" in st.secrets:
            return {
                "api_key": st.secrets["api"]["api_key"],
                "base_url": st.secrets["api"].get("base_url", "https://api.moonshot.cn/v1"),
                "model_name": st.secrets["api"].get("model_name", "moonshot-v1-8k"),
                "provider": st.secrets["api"].get("provider", "Kimi (Moonshot)")
            }
    except Exception:
        pass

    # 其次检查 Session State
    if "api_config" in st.session_state:
        return st.session_state.api_config

    return None


def render_sidebar():
    """渲染侧边栏配置界面"""
    with st.sidebar:
        st.markdown("## ⚙️ 系统配置")

        # 检查是否已有配置（Secrets 或 Session State）
        existing_config = get_api_config()

        if existing_config:
            st.success(f"✅ API 已配置: {existing_config['provider']}")
            with st.expander("查看/修改配置"):
                show_config_editor()
        else:
            st.warning("⚠️ 未检测到 API 配置")
            show_config_editor()

        st.divider()

        # 系统说明
        st.markdown("### 📋 系统说明")
        st.info("""
        **本系统核心价值:**

        1. 🔍 **智能提取**: 自动识别合同关键字段
        2. ⚡ **实时比对**: 秒级发现文档差异
        3. 🛡️ **风险预警**: 高亮显示不一致项
        4. 📊 **可视化报告**: 专业级质检输出

        **适用场景:**
        - 采购结果与合同核对
        - 招标文件审查
        - 合同版本比对
        """)

        st.divider()

        # 版本信息
        st.caption("Version 1.0.2 | Demo 版")

    # 返回配置
    config = get_api_config()
    if config:
        return config["api_key"], config["base_url"], config["model_name"]
    else:
        return None, None, None


def show_config_editor():
    """显示配置编辑器"""
    # 模型提供商选择
    provider = st.selectbox(
        "选择模型提供商",
        options=["Kimi (Moonshot)", "OpenAI", "自定义"],
        help="选择您使用的 AI 模型服务商"
    )

    # 根据选择自动填充默认配置
    if provider == "OpenAI":
        default_base_url = "https://api.openai.com/v1"
        default_model = "gpt-3.5-turbo"
        api_key_placeholder = "sk-..."
    elif provider == "Kimi (Moonshot)":
        default_base_url = "https://api.moonshot.cn/v1"
        default_model = "moonshot-v1-8k"
        api_key_placeholder = "请填入 Kimi API Key"
    else:  # 自定义
        default_base_url = "http://localhost:8000/v1"
        default_model = "your-model-name"
        api_key_placeholder = "your-api-key"

    # API Key 输入
    api_key = st.text_input(
        "API Key",
        type="password",
        placeholder=api_key_placeholder,
        help="输入您的 API 密钥，数据仅用于本次会话"
    )

    # 高级配置展开区
    with st.expander("🔧 高级配置"):
        base_url = st.text_input(
            "API Base URL",
            value=default_base_url,
            help="API 端点地址，支持 Kimi、本地部署等"
        )
        model_name = st.text_input(
            "模型名称",
            value=default_model,
            help="模型ID，如 gpt-3.5-turbo / moonshot-v1-8k"
        )

    # 确定按钮：保存配置到 session_state
    if st.button("✅ 确定", type="primary", use_container_width=True):
        if not api_key:
            st.error("请先输入 API Key")
        else:
            st.session_state.api_config = {
                "api_key": api_key,
                "base_url": base_url,
                "model_name": model_name,
                "provider": provider
            }
            st.success(f"{provider} 配置已保存！请刷新页面")
            st.rerun()


def render_main_ui():
    """渲染主界面"""
    # 页面标题和简介
    st.title("🏦 银行采购结果与合同一致性 AI 比对系统")
    st.markdown("""
    <div style='background-color: #f0f2f6; padding: 15px; border-radius: 10px; margin-bottom: 20px;'>
        <h4 style='margin: 0; color: #1f77b4;'>🎯 Demo 演示版</h4>
        <p style='margin: 5px 0 0 0; color: #555;'>
            本系统使用 <b>LangChain + GPT</b> 技术栈，实现采购文档与合同的全自动智能比对。
        </p>
    </div>
    """, unsafe_allow_html=True)

    # 双文件上传区域
    st.markdown("### 📁 文档上传")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**📄 采购结果通知书**")
        file_procurement = st.file_uploader(
            "上传采购结果文件",
            type=["txt", "docx"],
            key="procurement",
            help="支持 txt、docx 格式的电子文档"
        )

        # 显示预览
        if file_procurement:
            content = read_uploaded_file(file_procurement)
            with st.expander("👁️ 预览内容"):
                st.text(content[:500] + ("..." if len(content) > 500 else ""))

    with col2:
        st.markdown("**📋 待签合同**")
        file_contract = st.file_uploader(
            "上传合同文件",
            type=["txt", "docx"],
            key="contract",
            help="支持 txt、docx 格式的电子文档"
        )

        # 显示预览
        if file_contract:
            content = read_uploaded_file(file_contract)
            with st.expander("👁️ 预览内容"):
                st.text(content[:500] + ("..." if len(content) > 500 else ""))

    return file_procurement, file_contract


def render_extraction_results(info_a: ContractInfo, info_b: ContractInfo):
    """
    渲染信息提取结果

    Args:
        info_a: 文档A提取的信息
        info_b: 文档B提取的信息
    """
    st.markdown("---")
    st.markdown("### 📊 信息提取结果")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**📄 采购结果通知书**")
        result_container = st.container()
        with result_container:
            st.json(json.loads(info_a.model_dump_json()), expanded=True)

    with col2:
        st.markdown("**📋 待签合同**")
        result_container = st.container()
        with result_container:
            st.json(json.loads(info_b.model_dump_json()), expanded=True)


def render_comparison_report(results: list[ComparisonResult]):
    """
    渲染比对报告

    Args:
        results: 比对结果列表
    """
    st.markdown("---")
    st.markdown("### 🔍 智能比对报告")

    # 统计信息
    total_fields = len(results)
    matched_fields = sum(1 for r in results if r.is_match)
    mismatch_count = total_fields - matched_fields

    # 顶部统计卡片
    stat_col1, stat_col2, stat_col3, stat_col4 = st.columns(4)

    with stat_col1:
        st.metric("检查字段数", total_fields)
    with stat_col2:
        st.metric("一致字段", matched_fields, delta=f"{matched_fields/total_fields*100:.0f}%")
    with stat_col3:
        st.metric("不一致字段", mismatch_count, delta=f"-{mismatch_count}" if mismatch_count > 0 else None)
    with stat_col4:
        overall_status = "✅ 通过" if mismatch_count == 0 else "⚠️ 有风险"
        overall_color = "green" if mismatch_count == 0 else "orange"
        st.markdown(f"""
        <div style='text-align: center; padding: 10px; background-color: {"#d4edda" if mismatch_count == 0 else "#fff3cd"}; border-radius: 5px;'>
            <small>整体状态</small><br>
            <b style='font-size: 1.2em; color: {overall_color};'>{overall_status}</b>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("---")

    # 详细比对表格
    st.markdown("#### 字段级详细比对")

    for result in results:
        # 根据状态选择样式
        if result.is_match:
            status_icon = "✅"
            status_color = "#28a745"
            bg_color = "#d4edda"
            border_color = "#c3e6cb"
        else:
            status_icon = "❌"
            status_color = "#dc3545"
            bg_color = "#f8d7da"
            border_color = "#f5c6cb"

        # 创建比对项卡片
        with st.container():
            st.markdown(f"""
            <div style='
                background-color: {bg_color};
                border-left: 4px solid {status_color};
                padding: 15px;
                margin: 10px 0;
                border-radius: 5px;
            '>
                <div style='display: flex; justify-content: space-between; align-items: center;'>
                    <b>{status_icon} {result.field_name}</b>
                    <span style='
                        background-color: {status_color};
                        color: white;
                        padding: 2px 8px;
                        border-radius: 10px;
                        font-size: 0.8em;
                    '>{result.risk_level}</span>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # 显示具体值
            val_col1, val_col2 = st.columns(2)
            with val_col1:
                st.markdown(f"**文档A:** `{result.value_a or '(空)'}`")
            with val_col2:
                st.markdown(f"**文档B:** `{result.value_b or '(空)'}`")

    # 质检结论
    st.markdown("---")
    st.markdown("### 📋 质检结论")

    if mismatch_count == 0:
        st.success("""
        **✅ 质检通过**

        经 AI 智能比对，采购结果通知书与待签合同的关键信息完全一致，未发现差异项。

        **建议操作:** 可进入下一审批流程。
        """)
    else:
        high_risk_count = sum(1 for r in results if not r.is_match and r.risk_level == "高风险")

        if high_risk_count > 0:
            st.error(f"""
            **❌ 质检不通过 - 存在高风险项 ({high_risk_count}项)**

            系统检测到关键字段不一致，可能涉及重大合规风险，请务必人工复核！

            **建议操作:**
            1. 仔细核对上述标记为"高风险"的差异项
            2. 联系供应商确认信息变更原因
            3. 必要时重新发起采购流程
            """)
        else:
            st.warning(f"""
            **⚠️ 质检需关注 - 存在差异 ({mismatch_count}项)**

            发现字段不一致，但均为中低风险项，建议人工确认。

            **建议操作:**
            1. 核对差异项是否为允许的表述差异
            2. 确认合同条款变更是否经过审批
            """)


def render_processing_progress():
    """渲染处理进度"""
    progress_container = st.container()
    with progress_container:
        progress_bar = st.progress(0)
        status_text = st.empty()

        return progress_bar, status_text


# ============================================
# 第六部分: 主程序入口
# ============================================

def main():
    """
    应用程序主入口函数
    负责协调整个流程: UI 渲染 -> 文档处理 -> AI 提取 -> 比对分析 -> 报告生成
    """

    # 设置页面配置
    st.set_page_config(
        page_title="银行采购合同 AI 比对系统",
        page_icon="🏦",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    # 步骤1: 渲染侧边栏，获取配置
    api_key, base_url, model_name = render_sidebar()

    # 步骤2: 渲染主界面，获取上传文件
    file_procurement, file_contract = render_main_ui()

    # 步骤3: 处理按钮
    st.markdown("---")

    # 检查是否满足处理条件
    can_process = (
        file_procurement is not None and
        file_contract is not None and
        api_key is not None and
        base_url is not None and
        model_name is not None
    )

    if not can_process:
        st.info("""
        📌 **操作提示:**
        1. 在左侧边栏选择模型提供商并输入 API Key，点击"确定"
        2. 上传【采购结果通知书】和【待签合同】两份文件
        3. 点击下方的"🚀 开始智能比对"按钮
        """)

    # 开始处理按钮
    if st.button(
        "🚀 开始智能比对",
        type="primary",
        disabled=not can_process,
        use_container_width=True
    ):
        # 主处理流程
        try:
            # 创建状态容器
            status_container = st.container()

            with status_container:
                # 步骤1: 读取文档
                st.markdown("**步骤 1/4: 文档读取**")
                with st.spinner("正在读取上传的文档..."):
                    text_a = read_uploaded_file(file_procurement)
                    text_b = read_uploaded_file(file_contract)
                    st.success(f"✅ 文档读取完成 - A: {len(text_a)} 字符, B: {len(text_b)} 字符")

                # 步骤2: 初始化 LangChain
                st.markdown("**步骤 2/4: 初始化 AI 引擎**")
                with st.spinner(f"正在连接 {model_name} ..."):
                    extraction_chain = create_extraction_chain(api_key, base_url, model_name)
                    st.success(f"✅ AI 引擎初始化完成 - 使用模型: {model_name}")

                # 步骤3: 信息提取
                st.markdown("**步骤 3/4: 智能信息提取**")

                # 文档A提取
                with st.spinner("🤖 正在分析【采购结果通知书】..."):
                    info_a = extract_document_info(text_a, extraction_chain)

                # 文档B提取
                with st.spinner("🤖 正在分析【待签合同】..."):
                    info_b = extract_document_info(text_b, extraction_chain)

                st.success("✅ 信息提取完成")

                # 步骤4: 比对分析
                st.markdown("**步骤 4/4: 一致性比对**")
                with st.spinner("正在比对字段差异..."):
                    comparison_results = compare_contracts(info_a, info_b)
                    st.success("✅ 比对分析完成")

            # 渲染提取结果
            render_extraction_results(info_a, info_b)

            # 渲染比对报告
            render_comparison_report(comparison_results)

            # 添加导出按钮 (模拟功能)
            st.markdown("---")
            export_col1, export_col2 = st.columns(2)
            with export_col1:
                if st.button("📥 导出 PDF 报告", use_container_width=True):
                    st.info("📋 PDF 导出功能在完整版中提供")
            with export_col2:
                if st.button("📊 导出 Excel 明细", use_container_width=True):
                    st.info("📋 Excel 导出功能在完整版中提供")

        except Exception as e:
            st.error(f"❌ 处理过程中发生错误: {str(e)}")
            st.exception(e)  # 在开发模式下显示详细错误信息


# 程序入口
if __name__ == "__main__":
    main()
