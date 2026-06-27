# app.py
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from visualization import get_hist, get_scatter, get_plot, get_mulheatMaps, get_WCG, filter_outliers

# 设置页面配置
st.set_page_config(page_title="新闻数据可视化看板", layout="wide")
st.title("新闻数据分析仪表板")

# 加载数据
@st.cache_data
def load_data():
    df = pd.read_csv('result_probs.csv')
    df['正文长度'] = df['正文'].astype(str).str.len()
    numeric_cols = ['点赞数', '评论数', '可疑率', '正文长度']
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

df_raw = load_data()          # 原始数据（数据概览使用）
numeric_cols = ['点赞数', '评论数', '可疑率', '正文长度']
col_display = {
    '点赞数': '点赞数',
    '评论数': '评论数',
    '可疑率': '可疑率（模型输出）',
    '正文长度': '正文长度（字符数）'
}

# 侧边栏：异常值剔除选项（仅影响可视化图表）
remove_outliers = st.sidebar.checkbox("剔除数值异常值（基于IQR）", value=False)
if remove_outliers:
    # 需要剔除异常值的数值列（不包括可疑率）
    outlier_cols = [c for c in numeric_cols if c != '可疑率']
    df_plot = filter_outliers(df_raw, outlier_cols)
    st.sidebar.info(f"已剔除异常值，剩余样本数: {len(df_plot)} (原始: {len(df_raw)})")
else:
    df_plot = df_raw

# 侧边栏选择功能
chart_type = st.sidebar.radio(
    "选择功能",
    ["数据概览", "直方图", "散点图", "折线图", "相关性热图", "词云图"]
)

# ------------------------------ 数据概览（始终使用原始数据） ------------------------------
if chart_type == "数据概览":
    st.subheader("原始数据预览（前10行）")
    st.dataframe(df_raw.head(10))
    
    st.subheader("数据基本统计量（原始）")
    st.dataframe(df_raw[numeric_cols].describe())
    
    st.subheader("数据基本信息")
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("总样本数", len(df_raw))
    with col2:
        st.metric("数值特征数", len(numeric_cols))
    with col3:
        st.metric("缺失值总数", df_raw.isnull().sum().sum())
    
    st.subheader("各列缺失值统计")
    missing_df = pd.DataFrame({
        '缺失数量': df_raw.isnull().sum(),
        '缺失比例': (df_raw.isnull().sum() / len(df_raw)).round(4)
    })
    st.dataframe(missing_df)

# ------------------------------ 直方图（使用过滤后的数据） ------------------------------
elif chart_type == "直方图":
    st.subheader("直方图：变量分布")
    selected_x = st.multiselect(
        "选择要绘制直方图的变量（最多9个）",
        options=numeric_cols,
        format_func=lambda x: col_display.get(x, x),
        default=numeric_cols[:2]
    )
    if len(selected_x) > 9:
        st.error("最多选择9个变量")
    elif selected_x:
        log_y = st.checkbox("Y轴使用对数刻度", value=False)
        x_islog = [log_y] * len(selected_x)
        # 确保 df_plot 非空
        if len(df_plot) == 0:
            st.error("过滤后无数据，请取消异常值剔除选项")
        else:
            fig = get_hist(df_plot, x_names=selected_x, x_islog=x_islog)
            st.pyplot(fig)
    else:
        st.info("请至少选择一个变量")

# ------------------------------ 散点图（使用过滤后的数据） ------------------------------
elif chart_type == "散点图":
    st.subheader("散点图：两变量关系")
    col1, col2 = st.columns(2)
    with col1:
        x_var = st.selectbox("X轴变量", options=numeric_cols, format_func=lambda x: col_display.get(x, x))
    with col2:
        y_var = st.selectbox("Y轴变量", options=numeric_cols, format_func=lambda x: col_display.get(x, x), index=1)
    x_log = st.checkbox("X轴使用对数刻度", value=False)
    if x_var and y_var:
        if len(df_plot) == 0:
            st.error("过滤后无数据，请取消异常值剔除选项")
        else:
            fig = get_scatter(df_plot, x_names=[x_var], y_names=[y_var], x_islog=[x_log])
            st.pyplot(fig)
    else:
        st.info("请选择X和Y变量")

# ------------------------------ 折线图（使用过滤后的数据） ------------------------------
elif chart_type == "折线图":
    st.subheader("折线图：趋势关系")
    col1, col2 = st.columns(2)
    with col1:
        x_var = st.selectbox("X轴变量", options=numeric_cols, format_func=lambda x: col_display.get(x, x))
    with col2:
        y_var = st.selectbox("Y轴变量", options=numeric_cols, format_func=lambda x: col_display.get(x, x), index=1)
    x_log = st.checkbox("X轴使用对数刻度", value=False)
    if x_var and y_var:
        if len(df_plot) == 0:
            st.error("过滤后无数据，请取消异常值剔除选项")
        else:
            fig = get_plot(df_plot, x_names=[x_var], y_names=[y_var], x_islog=[x_log])
            st.pyplot(fig)
    else:
        st.info("请选择X和Y变量")

# ------------------------------ 相关性热图（使用过滤后的数据） ------------------------------
elif chart_type == "相关性热图":
    st.subheader("特征相关性矩阵")
    selected_cols = st.multiselect(
        "选择参与相关性计算的变量",
        options=numeric_cols,
        format_func=lambda x: col_display.get(x, x),
        default=numeric_cols
    )
    annot = st.checkbox("显示相关系数数值", value=True)
    if len(selected_cols) >= 2:
        if len(df_plot) == 0:
            st.error("过滤后无数据，请取消异常值剔除选项")
        else:
            fig = get_mulheatMaps(df_plot, cols_names=selected_cols, annot=annot)
            st.pyplot(fig)
    else:
        st.info("请至少选择两个变量")

# ------------------------------ 词云图（使用原始数据，因为词云基于文本，不受数值异常值影响） ------------------------------
elif chart_type == "词云图":
    st.subheader("所有新闻词云图（基于正文+标题）")
    with st.spinner("正在生成词云图，请稍候..."):
        fig = get_WCG(df_raw)   # 词云使用原始文本，不受数值过滤影响
    st.pyplot(fig)

# 侧边栏说明
st.sidebar.markdown("---")
st.sidebar.info(
    "数据来自 result_probs.csv，已预处理。\n"
    "- 数据概览：展示原始数据及统计量\n"
    "- 勾选「剔除异常值」后，可视化图表将移除点赞数、评论数、正文长度的 IQR 异常值\n"
    "- 词云图始终基于原始文本"
)