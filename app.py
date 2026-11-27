
import streamlit as st
import pandas as pd
import plotly.express as px

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

st.set_page_config(
    page_title="S&M Business Analytics",
    page_icon="📊",
    layout="wide"
)

st.markdown("""
<style>

    .stApp {
        background-color: #0F172A;
        color: #FFFFFF;
    }

    [data-testid="stHeader"] {
        background-color: #0F172A;
    }

    [data-testid="stSidebar"] {
        background-color: #1E293B;
    }

    h1 {
        color: #00BFFF !important;
    }

    h2, h3, p, label {
        color: #FFFFFF !important;
    }

</style>
""", unsafe_allow_html=True)


st.markdown("""
<style>

    [data-testid="stMetricValue"] {
        color: #38BDF8 !important;
        font-weight: bold;
    }

    [data-testid="stMetricLabel"] {
        color: #F8FAFC !important;
    }

</style>
""", unsafe_allow_html=True)

st.markdown("""
<style>

    /* Fundo dos indicadores */
    [data-testid="stMetric"] {
        background-color: #1E293B;
        padding: 20px;
        border-radius: 12px;
    }

    /* Valores dos indicadores */
    [data-testid="stMetricValue"] {
        color: #38BDF8 !important;
        font-size: 32px;
        font-weight: bold;
    }

    /* Títulos dos indicadores */
    [data-testid="stMetricLabel"] {
        color: #F8FAFC !important;
        font-size: 16px;
    }

</style>
""", unsafe_allow_html=True)
# Barra lateral
st.sidebar.title("UNISENAI")

st.sidebar.subheader("Pós-graduação")

st.sidebar.write("Data Science e Big Data na Indústria")

st.sidebar.divider()

st.sidebar.subheader("Disciplina")

st.sidebar.write("Python para Data Science")

st.sidebar.write("Professor: Daniel Vieira")
st.sidebar.write("Data: 28/11/2026")

st.sidebar.divider()

st.sidebar.subheader("Tecnologias utilizadas")

st.sidebar.markdown("""
- Python
- Pandas
- Plotly
- Streamlit
- Scikit-learn
""")

# Área principal
st.title("S&M Business Analytics")

st.subheader("Dashboard de análise de vendas industriais")

st.markdown("""
Esta aplicação tem como objetivo realizar a análise de dados
de vendas industriais, utilizando técnicas de visualização
de dados e aprendizado de máquina com o algoritmo K-Means.
""")


# Área principal
#st.title("S&M Business Analytics")

#st.subheader("Dashboard de análise de vendas industriais")

# =====================================
# CONFIGURAÇÕES NA BARRA LATERAL
# =====================================

st.sidebar.divider()

st.sidebar.subheader("Configurações da análise")

# Carregar arquivo CSV
arquivo = st.sidebar.file_uploader(
    "Selecione a base de vendas",
    type=["csv"]
)

if arquivo is not None:

    df = pd.read_csv(arquivo)

    # =====================================
    # FILTROS NA BARRA LATERAL
    # =====================================

    mes = st.sidebar.selectbox(
        "Selecione o mês",
        df["mes"].unique()
    )

    k = st.sidebar.slider(
        "Número de clusters", 2, 6, 3
    )

    df_mes = df[df["mes"] == mes]

    # =====================================
    # INDICADORES NA PARTE SUPERIOR
    # =====================================

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Faturamento mensal",
        f"R$ {df_mes['faturamento_rs'].sum():.2f}"
    )

    col2.metric(
        "Unidades vendidas",
        df_mes["unidades_vendidas"].sum()
    )

    col3.metric(
        "Produtos diferentes",
        df_mes["produto"].nunique()
    )

    st.divider()

    # =====================================
    # ANÁLISE DE VENDAS
    # =====================================

    st.subheader(f"Análise de vendas - {mes}")

    # Gráfico de barras
    vendas = df_mes.groupby(
        "produto", as_index=False
    )["unidades_vendidas"].sum()

    fig_barras = px.bar(
        vendas,
        x="produto",
        y="unidades_vendidas",
        color="produto",
        text_auto=True,
        title=f"Quantidade vendida por produto - {mes}"
    )

    # Gráfico de setores
    faturamento = df_mes.groupby(
        "produto", as_index=False
    )["faturamento_rs"].sum()

    fig_setor = px.pie(
        faturamento,
        names="produto",
        values="faturamento_rs",
        title=f"Participação no faturamento - {mes}"
    )

    fig_setor.update_traces(
        textinfo="label+percent"
    )

    # Exibir gráficos lado a lado
    col1, col2 = st.columns(2)

    col1.plotly_chart(fig_barras)
    col2.plotly_chart(fig_setor)

    # =====================================
    # MACHINE LEARNING - K-MEANS
    # =====================================

    st.divider()

    st.subheader("Agrupamento com K-Means")

    # Selecionar atributos
    X = df[["unidades_vendidas", "faturamento_rs"]]

    # Normalizar os dados
    scaler = StandardScaler()
    X_normalizado = scaler.fit_transform(X)

    # =====================================
    # MÉTODO DO COTOVELO
    # =====================================

    inercias = []

    for i in range(1, 11):

        modelo_cotovelo = KMeans(
            n_clusters=i,
            random_state=42,
            n_init=10
        )

        modelo_cotovelo.fit(X_normalizado)

        inercias.append(modelo_cotovelo.inertia_)

    # Criar DataFrame do método do cotovelo
    df_cotovelo = pd.DataFrame({
        "clusters": range(1, 11),
        "inercia": inercias
    })

    # Gerar gráfico do cotovelo
    fig_cotovelo = px.line(
        df_cotovelo,
        x="clusters",
        y="inercia",
        markers=True,
        title="Método do cotovelo",
        labels={
            "clusters": "Número de clusters",
            "inercia": "Inércia"
        }
    )

    # Destacar o número de clusters selecionado
    fig_cotovelo.add_vline(
        x=k,
        line_dash="dash",
        line_color="red",
        annotation_text=f"K = {k}"
    )

    fig_cotovelo.update_xaxes(dtick=1)

    # =====================================
    # TREINAR O MODELO K-MEANS
    # =====================================

    modelo = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    # Identificar os clusters
    df["cluster"] = modelo.fit_predict(X_normalizado)
    df["cluster"] = df["cluster"].astype(str)

    # Gráfico de dispersão
    fig = px.scatter(
        df,
        x="unidades_vendidas",
        y="faturamento_rs",
        color="cluster",
        hover_data=["produto", "mes"],
        title=f"Agrupamento de vendas - K = {k}"
    )

    # Exibir gráficos lado a lado
    col3, col4 = st.columns(2)

    col3.plotly_chart(fig_cotovelo)
    col4.plotly_chart(fig)

    # =====================================
    # EXIBIR BASE DE DADOS
    # =====================================

    st.divider()

    with st.expander("Visualizar base de dados original"):
        st.dataframe(df.drop(columns=["cluster"]))

    with st.expander("Visualizar resultados do agrupamento"):
        st.dataframe(df)

else:

    st.info("Selecione uma base de vendas na barra lateral.")

# Rodapé
st.divider()

st.caption(
    "Python para Data Science | UNISENAI | 2026"
)
