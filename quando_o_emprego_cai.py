# -*- coding: utf-8 -*-
"""Replicação autocontida dos resultados principais do artigo "Indicadores Antecedentes para Possível Queda de Emprego"
(Alexandre Ywata, 11/12/2026).

Autor: Alexandre Ywata

Feito para rodar no Spyder, célula por célula (# %%) ou inteiro (F5); roda também com `python quando_o_emprego_cai.py`.
Não grava nenhum arquivo: as séries baixadas ficam em memória (dicionários `brutos` e `dados`), as tabelas ficam
como DataFrames no editor de variáveis, os gráficos são só exibidos (dicionário `figuras`) e os números principais
são impressos no console.

Etapas:
    1. baixa o histórico de todas as variáveis nas APIs públicas, sem chave de acesso: BCB (SGS e Focus), IBGE
       (SIDRA), FRED, Cboe, Ipeadata e BCRP;
    2. monta o índice de estresse do termômetro de recessão (27 componentes em 5 blocos) e o reconstrói em cada fim
       de mês desde 1995 e na data da leitura, só com o que estava publicado em cada data;
    3. mede a variação mensal dessazonalizada do emprego formal (Caged) e da ocupação (PME antiga, PME e PNAD
       Contínua, emendadas) com o ajuste sazonal refeito a cada divulgação, só com os dados até ela; o evento é a
       primeira detecção, numa divulgação, de 3 meses ou mais de queda seguidos (uma sequência já detectada que
       reaparece depois de uma revisão não conta de novo). Monta, para cada origem, o rótulo "uma detecção é
       divulgada nos 12 meses seguintes" e o sinal "o último mês publicado caiu"; janelas sem evento que contêm uma
       divulgação em que a detecção não poderia ser vista (sem história para o ajuste sazonal) ficam fora;
    4. estima, na data da leitura, o logit do artigo (estresse e sinal do último mês) e a referência (frequência
       histórica dado o último mês) e calcula as probabilidades para os próximos 12 meses;
    5. desenha os gráficos.

Bibliotecas: pandas, numpy, statsmodels, matplotlib e requests (todas vêm com o Anaconda).
Tempo total: de 3 a 6 minutos (1 a 3 de download, conforme as APIs, e 2 a 3 de cálculo).

Os números mudam com a data: cada rodada usa tudo o que já foi publicado até o dia. No artigo, a leitura de 11/12/2026
deu 49,0% para o emprego formal (referência: 16,3%) e 94,0% para a ocupação (referência: 95,7%). Para cortar os dados
numa data, troque DATA_FIM abaixo. As APIs devolvem dados revisados: uma data passada não reproduz exatamente o que se
via naquele dia.

A probabilidade é a de os dados mostrarem pelo menos três quedas seguidas, sem perda mínima: a ocupação pode
terminar os 12 meses acima do nível inicial mesmo com o evento (no artigo, isso ocorreu em 32 das 45 datas com evento
entre 2015 e 2025, em janelas que se sobrepõem).

O texto e o código são material de pesquisa, e não devem ser usados ou entendidos como recomendação de investimento.
"""

# %% 0. Configuração
import io
import ssl
import time
import urllib.parse
import warnings

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import statsmodels.api as sm
from requests.adapters import HTTPAdapter
from statsmodels.tsa.seasonal import STL

warnings.filterwarnings("ignore")
pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 20)

# Data da leitura: None usa tudo o que já foi publicado até hoje. Uma data ("AAAA-MM-DD") descarta o que saiu depois.
DATA_FIM = None
HOJE = (pd.Timestamp(DATA_FIM) if DATA_FIM else pd.Timestamp.today()).normalize()
INICIO = "1990-01-01"                              # início do histórico baixado

# Índice de estresse (termômetro de recessão)
JANELA_Z, MIN_HISTORICO, CLIP = 60, 36, 4.0       # escore z: janela móvel, mínimo de observações, limite
MIN_COMPONENTES, MIN_BLOCOS = 4, 3
MAX_DEFASAGEM = 4                  # componente com dado mais velho que isso (meses) fica fora
MES_EMBIG = pd.Timestamp("2024-08-01")  # EMBI+ (Ipeadata) até jul/2024, EMBIG (BCRP) depois
DIAS_UTEIS_PARCIAL = 22            # janela das séries diárias de média mensal numa data no meio do mês

# Eventos de queda do emprego
MESES_QUEDA = 3                    # meses seguidos de queda que formam uma sequência
JANELA_STL = 13                    # janela sazonal do STL (o artigo mostra a sensibilidade com 7)
JUNTA_MESES = 6                    # sequências separadas por até 6 meses formam um episódio
HORIZONTE = 12                     # meses à frente
INICIO_ORIGENS = "1995-01-31"      # primeira origem (fim de mês) da amostra de estimação
ATRASO = {"caged": 35, "pnad": 35, "pme": 30, "pme_antiga": 30}  # dias do fim do mês até a divulgação
INICIO_PNAD = pd.Timestamp("2015-01-01")          # a ocupação usa a PNAD Contínua a partir daqui e a PME antes
PNAD_DIVULGADA_DESDE = pd.Timestamp("2015-03-12")  # primeira divulgação mensal da PNAD Contínua
MAX_DEFASAGEM_ESTADO = 3           # na ocupação emendada, fonte com último mês mais velho que isso não dá o sinal
QUEBRA_CAGED = pd.Timestamp("2020-01-01")         # Caged -> Novo Caged: variação de jan/2020 descartada
MIN_TREINO, MIN_EPISODIOS = 60, 2

ALVOS = {"emprego_formal": "Emprego formal (Caged)", "ocupacao": "Ocupação (PME antiga, PME e PNAD Contínua)"}
MODELOS = {"logit_estresse_flag": "modelo: logit do estresse e do sinal do último mês",
           "frequencia_cond": "referência: frequência histórica dado o último mês",
           "logit_estresse": "logit só do estresse",
           "frequencia": "frequência histórica"}
AZUL, CINZA, VERMELHO = "#2b6ca3", "#8a8a8a", "#c0392b"


def br(x, casas=1):
    """Número com vírgula decimal."""
    return f"{x:.{casas}f}".replace(".", ",")


def pct(x, casas=1):
    return f"{br(100 * x, casas)}%"


# %% 1. Download das séries
TIMEOUT, TENTATIVAS = 90, 6
CABECALHO = {"User-Agent": "quando-o-emprego-cai/1.0"}


class _AdaptadorTLS(HTTPAdapter):
    """Conexões HTTPS com o contexto SSL padrão do Python. No ambiente do Spyder 6 (urllib3 2.7), o FRED não responde
    à configuração TLS própria do urllib3 combinada com um User-Agent próprio; com o contexto padrão, responde."""

    def init_poolmanager(self, *args, **kwargs):
        kwargs["ssl_context"] = ssl.create_default_context()
        return super().init_poolmanager(*args, **kwargs)


SESSAO = requests.Session()
SESSAO.mount("https://", _AdaptadorTLS())


def _get(url, params=None, tentativas=None, timeout=None):
    """GET com novas tentativas (as APIs do BCB e do IBGE falham com frequência)."""
    if params:
        url = url + "?" + urllib.parse.urlencode(params, quote_via=urllib.parse.quote, safe="[],'$")
    erro = None
    for tentativa in range(tentativas or TENTATIVAS):
        try:
            r = SESSAO.get(url, timeout=timeout or TIMEOUT, headers=CABECALHO)
            if r.status_code == 404:
                return None
            r.raise_for_status()
            if "json" in url.lower() and "graph.csv" not in url:
                r.json()  # o SGS às vezes responde 200 com uma página de erro em HTML
            return r
        except (requests.RequestException, ValueError) as e:
            erro = e
            time.sleep(5 * (tentativa + 1))  # espera crescente: 5, 10, 15... segundos
    raise RuntimeError(f"falha ao acessar {url}: {erro}")


def baixar_sgs(codigo):
    """Série do SGS (BCB), em janelas de 10 anos (limite da API para séries diárias)."""
    ini, fim, partes = pd.Timestamp(INICIO), HOJE, []
    while ini <= fim:
        fim_janela = min(ini + pd.DateOffset(years=10) - pd.Timedelta(days=1), fim)
        r = _get(f"https://api.bcb.gov.br/dados/serie/bcdata.sgs.{codigo}/dados",
                 {"formato": "json", "dataInicial": f"{ini:%d/%m/%Y}", "dataFinal": f"{fim_janela:%d/%m/%Y}"})
        if r is not None and r.json():
            partes.append(pd.DataFrame(r.json()))
        ini = fim_janela + pd.Timedelta(days=1)
    df = pd.concat(partes, ignore_index=True)
    return pd.Series(pd.to_numeric(df["valor"], errors="coerce").to_numpy(),
                     index=pd.to_datetime(df["data"], format="%d/%m/%Y"))


def _sidra(codigo, nivel):
    """Séries mensais de uma consulta ao SIDRA (IBGE, API v3): código = 'tabela/variavel[/classificacao[categoria]]'."""
    partes = codigo.split("/")
    params = {"localidades": f"{nivel}[all]"}
    if len(partes) > 2:
        params["classificacao"] = partes[2]
    js = _get(f"https://servicodados.ibge.gov.br/api/v3/agregados/{partes[0]}/periodos/all/variaveis/{partes[1]}",
              params).json()
    saida = []
    for res in js[0]["resultados"]:
        for s in res["series"]:
            datas = [pd.Timestamp(int(p[:4]), int(p[4:]), 1) for p in s["serie"]]
            saida.append(pd.Series(pd.to_numeric(list(s["serie"].values()), errors="coerce"),
                                   index=pd.DatetimeIndex(datas), dtype="float64"))
    return saida


def baixar_sidra(codigo):
    """Série nacional do SIDRA."""
    return _sidra(codigo, "N1")[0]


def baixar_sidra_rm(codigo):
    """Soma das 6 regiões metropolitanas da PME (SIDRA, nível N7)."""
    regioes = _sidra(codigo, "N7")
    if len(regioes) != 6:
        raise RuntimeError(f"PME: esperadas 6 regiões metropolitanas, vieram {len(regioes)}")
    return pd.concat(regioes, axis=1).dropna().sum(axis=1)


def baixar_fred(codigo):
    """Série do FRED. Se fred.stlouisfed.org não responder (bloqueio intermitente em algumas redes), usa o ALFRED,
    o espelho do mesmo banco de dados do Fed de St. Louis, que traz a mesma série na versão mais recente."""
    try:
        r = _get("https://fred.stlouisfed.org/graph/fredgraph.csv", {"id": codigo}, tentativas=3, timeout=30)
    except RuntimeError:
        print(f"  FRED sem resposta para {codigo}; tentando o ALFRED")
        r = _get("https://alfred.stlouisfed.org/graph/alfredgraph.csv", {"id": codigo}, tentativas=3, timeout=30)
    df = pd.read_csv(io.StringIO(r.text), na_values=["."])
    return pd.Series(df.iloc[:, 1].to_numpy(dtype="float64"), index=pd.to_datetime(df.iloc[:, 0]))


def baixar_cboe(codigo):
    df = pd.read_csv(io.StringIO(_get(f"https://cdn-api.cboe.com/api/global/us_indices/daily_prices/"
                                      f"{codigo}_History.csv").text))
    datas = pd.to_datetime(df["DATE"], format="%m/%d/%Y")
    return pd.Series(pd.to_numeric(df["CLOSE"], errors="coerce").to_numpy(), index=datas).dropna().sort_index()


def baixar_ipea(codigo):
    r = _get(f"http://www.ipeadata.gov.br/api/odata4/ValoresSerie(SERCODIGO='{codigo}')")
    df = pd.DataFrame(r.json()["value"])
    return pd.Series(df["VALVALOR"].to_numpy(dtype="float64"), index=pd.to_datetime(df["VALDATA"].str[:10])).sort_index()


def baixar_bcrp(codigo):
    """Série diária do BCRPData (Banco Central de Reserva do Peru); datas com meses em espanhol."""
    url = (f"https://estadisticas.bcrp.gob.pe/estadisticas/series/api/{codigo}/json/2016-01-04/"
           f"{HOJE:%Y-%m-%d}")
    linhas = pd.DataFrame(_get(url).json()["periods"])
    partes = linhas["name"].str.extract(r"(\d{2})\.([A-Za-z]{3})\.(\d{2})")
    meses = {m: i for i, m in enumerate("Ene Feb Mar Abr May Jun Jul Ago Set Oct Nov Dic".split(), 1)}
    datas = pd.to_datetime({"year": 2000 + partes[2].astype(int), "month": partes[1].map({**meses, "Sep": 9}),
                            "day": partes[0].astype(int)})
    valores = pd.to_numeric(linhas["values"].str[0], errors="coerce")
    return pd.Series(valores.to_numpy(), index=datas).dropna().sort_index()


_FOCUS = {}


def baixar_focus(indicador, h):
    """Mediana Focus (BCB/Olinda): ano corrente (h=0), seguinte (h=1) ou inflação 12 meses à frente (h='12m')."""
    base = "https://olinda.bcb.gov.br/olinda/servico/Expectativas/versao/v1/odata/"
    if h == "12m":
        filtro = f"Indicador eq '{indicador}' and baseCalculo eq 0 and Suavizada eq 'S' and Data ge '{INICIO}'"
        r = _get(base + "ExpectativasMercadoInflacao12Meses",
                 {"$filter": filtro, "$select": "Data,Mediana", "$top": "200000", "$format": "json"})
        df = pd.DataFrame(r.json()["value"])
        return pd.Series(df["Mediana"].to_numpy(dtype="float64"), index=pd.to_datetime(df["Data"])).sort_index()
    if indicador not in _FOCUS:
        filtro = f"Indicador eq '{indicador}' and baseCalculo eq 0 and Data ge '{INICIO}'"
        r = _get(base + "ExpectativasMercadoAnuais",
                 {"$filter": filtro, "$select": "Data,DataReferencia,Mediana", "$top": "200000", "$format": "json"})
        df = pd.DataFrame(r.json()["value"])
        df["Data"] = pd.to_datetime(df["Data"])
        df["DataReferencia"] = df["DataReferencia"].astype(int)
        _FOCUS[indicador] = df
    df = _FOCUS[indicador]
    df = df[df["DataReferencia"] == df["Data"].dt.year + int(h)]
    return df.groupby("Data")["Mediana"].mean().sort_index()


# id: (descrição, fonte, código, regra para levar dados diários ao mês)
SERIES = {
    # índice de estresse
    "selic":                 ("Meta Selic", "sgs", "432", "last"),
    "spread":                ("Spread médio - total", "sgs", "20783", "last"),
    "cambio":                ("Câmbio R$/US$ (média do mês)", "sgs", "1", "mean"),
    "dbgg":                  ("Dívida bruta do governo geral (% PIB)", "sgs", "13762", "last"),
    "comprometimento":       ("Comprometimento de renda - serviço da dívida", "sgs", "29034", "last"),
    "comprometimento_juros": ("Comprometimento de renda - juros", "sgs", "29033", "last"),
    "inad_pf":               ("Inadimplência (>90 dias) - PF", "sgs", "21084", "last"),
    "inad_pj":               ("Inadimplência (>90 dias) - PJ", "sgs", "21083", "last"),
    "atraso_15_90_pf":       ("Atraso 15-90 dias - PF", "sgs", "21005", "last"),
    "atraso_15_90_pj":       ("Atraso 15-90 dias - PJ", "sgs", "21004", "last"),
    "cred_concessoes_sa":    ("Concessões de crédito - total (dessaz.)", "sgs", "24439", "last"),
    "cred_saldo":            ("Saldo de crédito - total", "sgs", "20539", "last"),
    "juros_pf":              ("Taxa média de juros - PF", "sgs", "20716", "last"),
    "emprego_formal":        ("Estoque de emprego formal (Caged)", "sgs", "28763", "last"),
    "ipca":                  ("IPCA (var. % mensal)", "sgs", "433", "last"),
    "ibcbr":                 ("IBC-Br (dessaz.)", "sgs", "24364", "last"),
    "desocupacao":           ("Taxa de desocupação (PNAD, trim. móvel)", "sidra", "6381/4099", "last"),
    "massa_renda_real":      ("Massa de rendimento real habitual (PNAD)", "sidra", "6392/6293", "last"),
    "ipca_12m":              ("IPCA - acumulado em 12 meses (oficial)", "sidra", "1737/2265", "last"),
    "pim":                   ("Produção industrial (PIM-PF, dessaz.)", "sidra", "8888/12607/544[129314]", "last"),
    "pmc":                   ("Varejo - volume (PMC, dessaz.)", "sidra", "8880/7170/11046[56734]", "last"),
    "pms":                   ("Volume de serviços (PMS, dessaz.)", "sidra", "5906/7168/11046[56726]", "last"),
    "focus_pib_0":           ("Focus PIB - ano corrente", "focus", "PIB Total|0", "last"),
    "focus_pib_1":           ("Focus PIB - ano seguinte", "focus", "PIB Total|1", "last"),
    "focus_ipca_12m":        ("Focus IPCA - 12 meses à frente", "focus", "IPCA|12m", "last"),
    "cmd_indice":            ("Índice de commodities FMI", "fred", "PALLFNFINDEXM", "last"),
    "us_dolar":              ("Dólar amplo do Fed (média do mês)", "fred", "DTWEXBGS", "mean"),
    "us_industria":          ("Produção industrial dos EUA", "fred", "INDPRO", "last"),
    "vix":                   ("VIX (média do mês)", "cboe", "VIX", "mean"),
    "embi_br":               ("EMBI+ Brasil (média do mês)", "ipea", "JPM366_EMBI366", "mean"),
    "embig_br":              ("EMBIG Brasil (média do mês)", "bcrp", "PD43665XD", "mean"),
    # ocupação (o emprego formal é a série do Caged acima)
    "pnad_ocupados":         ("Pessoas ocupadas (PNAD Contínua, trim. móvel)", "sidra", "6318/1641/629[32387]", "last"),
    "pme_ocupados":          ("Pessoas ocupadas (PME, 6 regiões metropolitanas)", "sidra_rm", "2057/916/12072[0]",
                              "last"),
    "pme_antiga_ocupados":   ("Pessoas ocupadas (PME antiga, 6 regiões metropolitanas)", "sidra_rm", "10/5", "last"),
}
OCUPACAO = ("pnad_ocupados", "pme_ocupados", "pme_antiga_ocupados")


def baixar(sid):
    _, fonte, codigo, _ = SERIES[sid]
    funcoes = {"sgs": baixar_sgs, "sidra": baixar_sidra, "sidra_rm": baixar_sidra_rm, "fred": baixar_fred,
               "cboe": baixar_cboe, "ipea": baixar_ipea, "bcrp": baixar_bcrp}
    if fonte == "focus":
        return baixar_focus(*codigo.split("|"))
    return funcoes[fonte](codigo)


def para_mensal(s, sid):
    """Leva a série ao início do mês, agregando dados diários pela regra da série."""
    s = s.dropna().sort_index()
    if s.empty:
        return s
    return s.resample("MS").agg(SERIES[sid][3]).dropna()


# Rodando esta célula de novo no Spyder, só as séries que ainda faltam são baixadas (apague `brutos` com
# `del brutos` para baixar tudo outra vez). Uma série que falha não interrompe as outras: as que falharam são
# tentadas de novo ao fim da rodada, depois de uma pausa (o FRED às vezes derruba a conexão por alguns minutos).
if "brutos" not in globals():
    brutos = {}
for rodada in range(3):
    faltam = [sid for sid in SERIES if sid not in brutos]
    if not faltam:
        break
    if rodada:
        print(f"\nNova tentativa em 60 s para: {', '.join(faltam)}")
        time.sleep(60)
    for sid in faltam:
        t0 = time.time()
        try:
            serie = baixar(sid).dropna().sort_index()
        except RuntimeError as e:
            print(f"{sid:22s} {SERIES[sid][1]:8s} FALHOU: {e}")
            continue
        brutos[sid] = serie
        print(f"{sid:22s} {SERIES[sid][1]:8s} {len(serie):6d} obs, {serie.index.min():%Y-%m-%d} a "
              f"{serie.index.max():%Y-%m-%d} ({time.time() - t0:.0f}s)")
faltam = [sid for sid in SERIES if sid not in brutos]
if faltam:
    raise RuntimeError(f"Não foi possível baixar: {', '.join(faltam)}. Rode esta célula de novo mais tarde; "
                       "as séries já baixadas ficam em memória.")
# corte na data da leitura (as séries de emprego são cortadas de novo pela data de divulgação, na etapa 3)
brutos = {sid: s[s.index <= HOJE] for sid, s in brutos.items()}
dados = {sid: para_mensal(s, sid) for sid, s in brutos.items()}


def real_exante(nominal, inflacao_esperada):
    a, b = nominal.align(inflacao_esperada, join="inner")
    return (100 * ((1 + a / 100) / (1 + b / 100) - 1)).dropna()


# %% 2. Índice de estresse: componentes, escores z, blocos e reconstrução em cada data
def _mensal(s):
    return s.dropna().asfreq("MS")


def _aa(s, h=12):
    return 100 * _mensal(s).pct_change(h)


def _tri_contra_tri(s, h=3):
    m = _mensal(s).rolling(h).mean()
    return 100 * (m / m.shift(h) - 1)


def _deflacionar(valor, ipca_mensal):
    indice = (1 + ipca_mensal.dropna() / 100).cumprod()
    a, b = valor.align(indice, join="inner")
    return a * indice.iloc[-1] / b


def _focus_pib_12m(d):
    """PIB esperado 12 meses à frente: anos corrente e seguinte ponderados pelo mês."""
    cy, ny = _mensal(d["focus_pib_0"]).align(_mensal(d["focus_pib_1"]), join="inner")
    w = (cy.index.month - 1) / 12
    return (1 - w) * cy + w * ny


def _concessoes_reais(d):
    m = _mensal(_deflacionar(d["cred_concessoes_sa"], d["ipca"])).rolling(3).mean()
    return 100 * ((m / m.shift(6)) ** 2 - 1)


def abertura_soberana(d):
    """Variação de 3 meses do spread soberano, sempre dentro da mesma série (EMBI+ até jul/2024, EMBIG depois)."""
    antigo, novo = _mensal(d["embi_br"]).diff(3), _mensal(d["embig_br"]).diff(3)
    return pd.concat([antigo[antigo.index < MES_EMBIG], novo[novo.index >= MES_EMBIG]]).asfreq("MS")


MON, CRED, TRAB, ATIV, EXT = "Monetário e financeiro", "Crédito e famílias", "Trabalho e renda", "Atividade", "Externo"
# (bloco, componente, transformação, sinal): sinal +1 quando valor maior = mais estresse
COMPONENTES = [
    (MON, "Juro real ex-ante (defasado 6m)", lambda d: _mensal(d["juro_real_selic"]).shift(6), +1),
    (MON, "Spread bancário - var. 12m (p.p.)", lambda d: _mensal(d["spread"]).diff(12), +1),
    (MON, "Câmbio (reais por dólar) - var. % a/a", lambda d: _aa(d["cambio"]), +1),
    (MON, "Dívida bruta/PIB - var. 12m (p.p.)", lambda d: _mensal(d["dbgg"]).diff(12), +1),
    (CRED, "Comprometimento de renda - var. 12m", lambda d: _mensal(d["comprometimento"]).diff(12), +1),
    (CRED, "Comprometimento de renda com juros - var. 12m", lambda d: _mensal(d["comprometimento_juros"]).diff(12), +1),
    (CRED, "Inadimplência >90 dias PF - var. 12m", lambda d: _mensal(d["inad_pf"]).diff(12), +1),
    (CRED, "Inadimplência >90 dias PJ - var. 12m", lambda d: _mensal(d["inad_pj"]).diff(12), +1),
    (CRED, "Atraso 15-90 dias PF - var. 12m", lambda d: _mensal(d["atraso_15_90_pf"]).diff(12), +1),
    (CRED, "Atraso 15-90 dias PJ - var. 12m", lambda d: _mensal(d["atraso_15_90_pj"]).diff(12), +1),
    (CRED, "Juros PF - var. 12m (p.p.)", lambda d: _mensal(d["juros_pf"]).diff(12), +1),
    (CRED, "Concessões reais dessaz. - var. 6m anualizada", _concessoes_reais, -1),
    (CRED, "Saldo de crédito real - var. % a/a",
     lambda d: 100 * _mensal(_deflacionar(d["cred_saldo"], d["ipca"])).pct_change(12), -1),
    (TRAB, "Emprego formal - var. % a/a", lambda d: _aa(d["emprego_formal"]), -1),
    (TRAB, "Desocupação - var. a/a (p.p.)", lambda d: _mensal(d["desocupacao"]).diff(12), +1),
    (TRAB, "Massa de renda real - var. % a/a", lambda d: _aa(d["massa_renda_real"]), -1),
    (TRAB, "IPCA 12m - var. 6m (p.p.)", lambda d: _mensal(d["ipca_12m"]).diff(6), +1),
    (ATIV, "IBC-Br - var. 3m/3m", lambda d: _tri_contra_tri(d["ibcbr"]), -1),
    (ATIV, "Produção industrial - var. 3m/3m", lambda d: _tri_contra_tri(d["pim"]), -1),
    (ATIV, "Varejo (PMC) - var. 3m/3m", lambda d: _tri_contra_tri(d["pmc"]), -1),
    (ATIV, "Serviços (PMS) - var. 3m/3m", lambda d: _tri_contra_tri(d["pms"]), -1),
    (ATIV, "Focus PIB 12m a frente - var. 3m", lambda d: _focus_pib_12m(d).diff(3), -1),
    (EXT, "Commodities FMI - var. % a/a", lambda d: _aa(d["cmd_indice"]), -1),
    (EXT, "Dólar global (DXY amplo) - var. % a/a", lambda d: _aa(d["us_dolar"]), +1),
    (EXT, "Produção industrial EUA - var. % a/a", lambda d: _aa(d["us_industria"]), -1),
    (EXT, "VIX (média do mês)", lambda d: _mensal(d["vix"]), +1),
    (EXT, "Spread soberano - abertura 3m (p.b.)", abertura_soberana, +1),
]
BLOCOS = list(dict.fromkeys(b for b, _, _, _ in COMPONENTES))
BLOCO_DE = {n: b for b, n, _, _ in COMPONENTES}
NOMES = [n for _, n, _, _ in COMPONENTES]

# Dias entre o fim do mês de referência e a divulgação (séries mensais), suposições constantes.
DIAS_PUBLICACAO = {
    "spread": 30, "inad_pf": 30, "inad_pj": 30, "atraso_15_90_pf": 30, "atraso_15_90_pj": 30, "juros_pf": 30,
    "cred_concessoes_sa": 30, "cred_saldo": 30, "dbgg": 32, "comprometimento": 60, "comprometimento_juros": 60,
    "emprego_formal": 35, "desocupacao": 30, "massa_renda_real": 30, "ipca": 10, "ipca_12m": 10,
    "ibcbr": 45, "pim": 35, "pmc": 45, "pms": 45, "cmd_indice": 15, "us_industria": 17,
}
# Séries diárias: dias entre a observação e ela estar pública (Focus e dólar do Fed saem uma vez por semana).
ATRASO_DIARIAS = {"cambio": 0, "selic": 0, "us_dolar": 7, "focus_pib_0": 7, "focus_pib_1": 7, "focus_ipca_12m": 7,
                  "vix": 0, "embi_br": 7, "embig_br": 7}
MERCADO = ("vix", "embi_br", "embig_br")       # entram pelo dado diário até a data (mês corrente incluído)
DIARIAS_MEDIA = tuple(k for k in ATRASO_DIARIAS if SERIES[k][3] == "mean")


def _zscore(x):
    janela = x.rolling(JANELA_Z, min_periods=MIN_HISTORICO)
    return ((x - janela.mean()) / janela.std()).clip(-CLIP, CLIP)


def _meses_entre(a, b):
    return (b.year - a.year) * 12 + b.month - a.month


def publico_ate(serie, dias, data):
    """Parte de uma série mensal já divulgada em `data`, supondo `dias` entre o fim do mês e a divulgação."""
    return serie[serie.index + pd.offsets.MonthEnd(0) + pd.Timedelta(days=dias) <= data]


def _media_ancorada(diaria, dia, dias_uteis=DIAS_UTEIS_PARCIAL):
    """Série mensal: em cada mês, a média dos `dias_uteis` dias úteis que terminam no dia `dia` daquele mês (ou no
    último dia dele, se o mês for mais curto)."""
    s = diaria.dropna().sort_index()
    meses = pd.date_range(s.index.min().to_period("M").to_timestamp(), s.index.max(), freq="MS")
    fins = (meses + pd.offsets.MonthEnd(0)).to_numpy()
    ancoras = pd.DatetimeIndex(np.minimum((meses + pd.Timedelta(days=dia - 1)).to_numpy(), fins))
    # âncora num fim de semana: a janela termina na sexta anterior e ainda tem `dias_uteis` dias
    inicios = pd.DatetimeIndex([pd.offsets.BDay().rollback(a) - pd.offsets.BDay(dias_uteis) for a in ancoras])
    acumulado = np.concatenate([[0.0], s.to_numpy(float).cumsum()])
    i_fim = s.index.searchsorted(ancoras, side="right")
    i_ini = s.index.searchsorted(inicios, side="right")
    n = (i_fim - i_ini).astype(float)
    n[n == 0] = np.nan
    return pd.Series((acumulado[i_fim] - acumulado[i_ini]) / n, index=meses).dropna()


def dados_publicos(data):
    """O que estava publicado em `data`: meses completos das séries mensais e diárias com a sua defasagem e, para
    VIX e spreads soberanos, os dias até a data. Numa data no meio do mês, as diárias de média mensal entram, em todo
    o histórico, pela média dos últimos 22 dias úteis terminando no mesmo dia do mês da sua última observação (assim
    o mês corrente, ainda incompleto, é comparado com janelas do mesmo tamanho)."""
    atrasos = {**DIAS_PUBLICACAO, **ATRASO_DIARIAS}
    pub = {k: publico_ate(dados[k], dias, data) for k, dias in atrasos.items() if k not in MERCADO}
    for k in MERCADO:
        pub[k] = para_mensal(brutos[k].loc[:data - pd.Timedelta(days=ATRASO_DIARIAS[k])], k)
    if data != data + pd.offsets.MonthEnd(0):
        mes = data.to_period("M").to_timestamp()
        for k in DIARIAS_MEDIA:
            s = brutos[k].loc[:data - pd.Timedelta(days=ATRASO_DIARIAS[k])]
            s = s[s.index < mes + pd.DateOffset(months=1)]
            if len(s) and s.index.max() >= mes:
                pub[k] = _media_ancorada(s, s.index.max().day)
    pub["juro_real_selic"] = real_exante(pub["selic"], pub["focus_ipca_12m"])
    return pub


def montar_indice(d, referencia):
    """Estresse no calendário de publicação: cada componente entra com o seu último dado. O escore z é calculado no
    calendário do próprio componente e deslocado pela defasagem de publicação na data, em todo o histórico.
    Devolve (estresse, blocos, escores z, defasagens em meses)."""
    referencia = pd.Timestamp(referencia)
    fechados = {k: v[v.index <= referencia] for k, v in d.items()}
    com_sinal = pd.concat({n: f(fechados) for _, n, f, _ in COMPONENTES}, axis=1).sort_index()
    com_sinal = com_sinal[NOMES] * pd.Series({n: s for _, n, _, s in COMPONENTES})
    z_proprio = com_sinal.apply(_zscore)
    z_proprio = z_proprio.reindex(pd.date_range(z_proprio.index.min(), referencia, freq="MS"))
    ultimos = z_proprio.apply(lambda c: c.last_valid_index())
    defas = pd.Series({c: _meses_entre(u, referencia) for c, u in ultimos.items() if pd.notna(u)}, dtype=float)
    usados = [c for c in NOMES if c in defas and defas[c] <= MAX_DEFASAGEM]
    z = pd.concat({c: z_proprio[c].shift(int(defas[c])) for c in usados}, axis=1)
    blocos_usados = [b for b in BLOCOS if any(BLOCO_DE[c] == b for c in usados)]
    blocos = pd.concat({b: z[[c for c in usados if BLOCO_DE[c] == b]].mean(axis=1) for b in blocos_usados}, axis=1)
    estresse = blocos.mean(axis=1).where(z.notna().sum(axis=1) >= MIN_COMPONENTES)
    estresse[blocos.notna().sum(axis=1) < min(MIN_BLOCOS, len(blocos_usados))] = np.nan
    return estresse, blocos, z, defas


def estresse_em(data):
    """Estresse do mês de `data`, montado só com o que estava publicado naquele dia."""
    mes = data.to_period("M").to_timestamp()
    try:
        estresse, _, _, _ = montar_indice(dados_publicos(data), mes)
    except (ValueError, KeyError):
        return np.nan
    return float(estresse.get(mes, np.nan))


# Origens: cada fim de mês desde jan/1995 e a data da leitura
ultimo_fim = HOJE if HOJE == HOJE + pd.offsets.MonthEnd(0) else HOJE + pd.offsets.MonthEnd(-1)
origens = pd.date_range(INICIO_ORIGENS, ultimo_fim, freq="ME")
if HOJE not in origens:
    origens = origens.append(pd.DatetimeIndex([HOJE]))
origens = pd.DatetimeIndex(origens, name="origem")

print(f"\nReconstruindo o estresse em {len(origens)} datas, de {origens[0]:%m/%Y} a {HOJE:%d/%m/%Y}, só com o que "
      "estava publicado em cada uma...")
t0 = time.time()
estresse = pd.Series([estresse_em(o) for o in origens], index=origens, name="estresse")
print(f"feito em {time.time() - t0:.0f}s")

# leitura de hoje em detalhe: blocos e componentes
_est, _blocos, _z, _defas = montar_indice(dados_publicos(HOJE), HOJE.to_period("M").to_timestamp())
_mes = HOJE.to_period("M").to_timestamp()
blocos_hoje = _blocos.loc[_mes].rename("escore médio do bloco").to_frame()
componentes_hoje = pd.DataFrame({"bloco": [BLOCO_DE[c] for c in _z.columns], "z": _z.loc[_mes],
                                 "defasagem_meses": _defas.reindex(_z.columns)}, index=_z.columns)
componentes_hoje["contribuicao"] = componentes_hoje.apply(
    lambda r: r["z"] / componentes_hoje.loc[componentes_hoje["bloco"] == r["bloco"], "z"].notna().sum()
    / blocos_hoje["escore médio do bloco"].notna().sum(), axis=1)
componentes_hoje = componentes_hoje.sort_values("contribuicao", ascending=False)


# %% 3. Emprego e ocupação: variação dessazonalizada, sequências de queda, sinal do último mês e rótulos
def variacao(nivel, fonte):
    """Variação mensal dessazonalizada (100 x diferença do log, STL robusto). Nas pesquisas domiciliares (PNAD e
    PME), a média de 3 meses dessa variação."""
    s = nivel.dropna().sort_index()
    s = s[s > 0]
    if len(s) < 3:
        return pd.Series(dtype="float64")
    d = 100 * np.log(s.asfreq("MS")).diff().iloc[1:]
    if fonte == "caged" and QUEBRA_CAGED in d.index:
        d.loc[QUEBRA_CAGED] = np.nan
    base = d.interpolate(limit_area="inside").dropna()
    if len(base) < 36:
        return pd.Series(dtype="float64")
    d = (base - STL(base, period=12, seasonal=JANELA_STL, robust=True).fit().seasonal).where(
        d.reindex(base.index).notna())
    if fonte != "caged":
        d = d.rolling(3).mean()
    return d.dropna()


def divulgacao(meses, atraso):
    """Data de divulgação: fim do mês mais `atraso` dias (ou `atraso(mes)` dias, quando muda com a fonte)."""
    idx = pd.DatetimeIndex(meses)
    if callable(atraso):
        return idx + pd.offsets.MonthEnd(0) + pd.to_timedelta([atraso(m) for m in idx], unit="D")
    return idx + pd.offsets.MonthEnd(0) + pd.Timedelta(days=atraso)


def sequencias(d):
    """Sequências de MESES_QUEDA ou mais variações negativas seguidas: início, mês que completa a sequência, fim."""
    saida, i, idx = [], 0, list(d.index)
    neg = (d < 0).to_numpy()
    while i < len(d):
        if neg[i]:
            j = i
            while j + 1 < len(d) and neg[j + 1] and (idx[j + 1].to_period("M") - idx[j].to_period("M")).n == 1:
                j += 1
            if j - i + 1 >= MESES_QUEDA:
                saida.append({"inicio": idx[i], "confirma": idx[i + MESES_QUEDA - 1], "fim": idx[j]})
            i = j + 1
        else:
            i += 1
    return saida


def tabela_sequencias(d, atraso):
    """Uma linha por sequência; o evento é a divulgação do 3º mês. `episodio` junta as sequências separadas por até
    JUNTA_MESES meses."""
    linhas, rotulo, fim_ep = [], None, None
    for c in sequencias(d):
        if rotulo is None or (c["inicio"].to_period("M") - fim_ep.to_period("M")).n > JUNTA_MESES:
            rotulo = f"{c['confirma']:%Y-%m}"
        fim_ep = c["fim"]
        linhas.append({"episodio": rotulo, **c, "divulgacao": divulgacao([c["confirma"]], atraso)[0]})
    return pd.DataFrame(linhas, columns=["episodio", "inicio", "confirma", "fim", "divulgacao"])


def tabela_episodios(d, seqs):
    """Uma linha por episódio: início, fim, meses, meses em queda e variação acumulada (%)."""
    linhas = []
    for rotulo, g in seqs.groupby("episodio", sort=False):
        ini, fim = g["inicio"].min(), g["fim"].max()
        trecho = d.loc[ini:fim]
        linhas.append({"episodio": rotulo, "inicio": ini, "fim": fim, "meses": (fim.to_period("M") -
                                                                                ini.to_period("M")).n + 1,
                       "meses_queda": int((trecho < 0).sum()), "sequencias": len(g),
                       "variacao_acumulada_pct": float(100 * (np.exp(trecho.sum() / 100) - 1)),
                       "divulgacao_3o_mes": g["divulgacao"].iloc[0]})
    return pd.DataFrame(linhas)


def safras(nivel, fonte):
    """(nível limpo, f), com f(n) = variação dessazonalizada só com as n primeiras observações: a safra da n-ésima
    divulgação, com o ajuste sazonal refeito só com os dados até ela. Memorizada, porque o sinal do último mês e as
    detecções usam as mesmas safras."""
    nivel = nivel.dropna().sort_index()
    memo = {}

    def f(n):
        if n not in memo:
            memo[n] = variacao(nivel.iloc[:n], fonte) if n else pd.Series(dtype="float64")
        return memo[n]
    return nivel, f


def publicacao_fonte(meses, fonte):
    """Divulgação de cada mês; a PNAD Contínua mensal só passou a ser divulgada em 12/3/2015."""
    pub = divulgacao(meses, ATRASO[fonte])
    if fonte == "pnad":
        pub = pd.DatetimeIndex(np.maximum(pub.values, np.datetime64(PNAD_DIVULGADA_DESDE)))
    return pub


def estado_tempo_real(nivel, fonte, origens, safra):
    """Em cada origem, com o ajuste sazonal refeito só com o que estava publicado: o sinal (o último mês publicado
    caiu), a divulgação do fim da última sequência de quedas confirmada e o último mês publicado."""
    pub = publicacao_fonte(nivel.index, fonte)
    memo, linhas = {}, []
    for o in origens:
        n = int((pub <= o).sum())
        if n not in memo:
            d = safra(n)
            if not len(d):
                memo[n] = (np.nan, pd.NaT, pd.NaT)
            else:
                seqs = sequencias(d)
                fim_pub = divulgacao([seqs[-1]["fim"]], ATRASO[fonte])[0] if seqs else pd.NaT
                memo[n] = (float(d.iloc[-1] < 0), fim_pub, d.index[-1])
        linhas.append(dict(zip(("sinal", "fim_sequencia_pub", "ultimo_mes"), memo[n])))
    return pd.DataFrame(linhas, index=origens)


def deteccoes(nivel, fonte, safra, valido=None, lacunas=None):
    """Sequências de quedas como vistas na divulgação. A cada novo mês t, com o ajuste refeito com os dados até t, há
    detecção se as variações publicadas terminam em MESES_QUEDA ou mais quedas seguidas e a safra anterior não
    terminava assim; revisões posteriores não a desfazem. A primeira safra com ajuste só fixa o estado. `valido(t)`:
    os meses que contam (o trecho da fonte na série emendada da ocupação). `lacunas` recebe os meses válidos em que uma
    detecção não poderia ser vista: sem história para o ajuste ou, na primeira safra, já terminando em sequência."""
    linhas, ativo, atual = [], None, None
    for n in range(1, len(nivel) + 1):
        t = nivel.index[n - 1]
        d = safra(n)
        conta = valido is None or valido(t)
        if not len(d):
            if conta and lacunas is not None:
                lacunas.append({"mes": t, "divulgacao": publicacao_fonte([t], fonte)[0]})
            continue
        if d.index[-1] != t:   # quebra da série (mês sem variação, como jan/2020 no Caged)
            continue
        k = 0
        while k < len(d) and d.iloc[-1 - k] < 0 and (
                k == 0 or (d.index[-k].to_period("M") - d.index[-1 - k].to_period("M")).n == 1):
            k += 1
        agora = k >= MESES_QUEDA
        if agora and ativo is None and conta and lacunas is not None:
            lacunas.append({"mes": t, "divulgacao": publicacao_fonte([t], fonte)[0]})
        if agora and ativo is False and conta:
            atual = {"inicio": d.index[-k], "confirma": t, "fim": t, "fonte": fonte}
            linhas.append(atual)
        elif agora and atual is not None:
            atual["fim"] = t
        if not agora:
            atual = None
        ativo = agora
    for c in linhas:
        c["divulgacao"] = publicacao_fonte([c["confirma"]], fonte)[0]
        c["fim_divulgado"] = publicacao_fonte([c["fim"]], fonte)[0]
    return linhas


def tabela_deteccoes(linhas):
    """Uma linha por evento. Uma detecção cuja sequência começa até o fim da última já detectada (a mesma sequência que
    reaparece depois de uma revisão) não é um novo evento: só estende o fim da anterior. `episodio` junta os eventos
    cujo início fica a até JUNTA_MESES meses do fim do episódio."""
    unicas = []
    for c in sorted(linhas, key=lambda x: x["confirma"]):
        if unicas and c["inicio"] <= unicas[-1]["fim"]:
            u = unicas[-1]
            u["fim"], u["fim_divulgado"] = max(u["fim"], c["fim"]), max(u["fim_divulgado"], c["fim_divulgado"])
            continue
        unicas.append(dict(c))
    saida, rotulo, fim_ep = [], None, None
    for c in unicas:
        if rotulo is None or (c["inicio"].to_period("M") - fim_ep.to_period("M")).n > JUNTA_MESES:
            rotulo, fim_ep = f"{c['confirma']:%Y-%m}", c["fim"]
        fim_ep = max(fim_ep, c["fim"])
        saida.append({"episodio": rotulo, **c})
    return pd.DataFrame(saida, columns=["episodio", "fonte", "inicio", "confirma", "fim", "divulgacao",
                                        "fim_divulgado"])


def rotulos(eventos, lacunas, estado, ultimo_mes, atraso):
    """Por origem: 1 se um evento (detecção na divulgação) sai em (origem, origem + 12 meses]. Ficam fora as origens
    com episódio em curso nos dados publicados até elas (uma sequência confirmada cujo último mês saiu há até
    JUNTA_MESES meses), as janelas que passam do último mês conhecido e as janelas sem evento que contêm uma
    divulgação em que a detecção não poderia ser vista (`lacunas`)."""
    ultimo = divulgacao([ultimo_mes], atraso)[0]
    linhas = []
    for o in estado.index:
        fim = o + pd.DateOffset(months=HORIZONTE)
        fim_pub, sinal = estado.at[o, "fim_sequencia_pub"], estado.at[o, "sinal"]
        em_curso = bool(pd.notna(fim_pub) and o <= fim_pub + pd.DateOffset(months=JUNTA_MESES))
        janela = eventos[(eventos["divulgacao"] > o) & (eventos["divulgacao"] <= fim)]
        cego = bool(((lacunas["divulgacao"] > o) & (lacunas["divulgacao"] <= fim)).any())
        valido = fim <= ultimo and not em_curso and pd.notna(sinal) and (len(janela) > 0 or not cego)
        linhas.append({"disponivel_em": fim + pd.Timedelta(days=atraso),
                       "alvo": float(len(janela) > 0) if valido else np.nan,
                       "episodios": tuple(dict.fromkeys(janela["episodio"])) if valido else (),
                       "sinal": sinal, "em_curso": em_curso, "censurada": cego and not len(janela)})
    return pd.DataFrame(linhas, index=estado.index)


# séries de emprego só até o que já estava divulgado na data da leitura
niveis = {"caged": brutos["emprego_formal"], "pnad": brutos["pnad_ocupados"], "pme": brutos["pme_ocupados"],
          "pme_antiga": brutos["pme_antiga_ocupados"]}
niveis = {f: s[divulgacao(s.index, ATRASO[f]) <= HOJE] for f, s in niveis.items()}
safra = {}
for f in list(niveis):
    niveis[f], safra[f] = safras(niveis[f], f)

print("\nRefazendo o ajuste sazonal em cada divulgação (sinal do último mês e detecções na divulgação)...")
t0 = time.time()
estados = {f: estado_tempo_real(s, f, origens, safra[f]) for f, s in niveis.items()}
variacoes = {f: variacao(s, f) for f, s in niveis.items()}   # série revisada, com toda a amostra (descritiva)

# Emprego formal: detecções do Caged
lacunas = {"emprego_formal": [], "ocupacao": []}
eventos_caged = tabela_deteccoes(deteccoes(niveis["caged"], "caged", safra["caged"],
                                           lacunas=lacunas["emprego_formal"]))
# Ocupação: cada mês conta na fonte que a série emendada usa para ele (PME antiga até o início da PME, PME até
# dez/2014, PNAD Contínua a partir de jan/2015); as outras fontes só atualizam o próprio estado
inicio_pme = variacoes["pme"].index.min()
trechos = {"pnad": lambda t: t >= INICIO_PNAD, "pme": lambda t: inicio_pme <= t < INICIO_PNAD,
           "pme_antiga": lambda t: t < inicio_pme}
_linhas = []
for f, valido in trechos.items():
    _linhas += deteccoes(niveis[f], f, safra[f], valido=valido, lacunas=lacunas["ocupacao"])
eventos_ocupacao = tabela_deteccoes(_linhas)
lacunas = {a: pd.DataFrame(v, columns=["mes", "divulgacao"]).sort_values("mes", ignore_index=True)
           for a, v in lacunas.items()}
print(f"feito em {time.time() - t0:.0f}s")

# Sequências da série revisada (descritivas: episódios e gráfico 1)
seq_caged = tabela_sequencias(variacoes["caged"], ATRASO["caged"])
var_ocupacao = (variacoes["pnad"][variacoes["pnad"].index >= INICIO_PNAD]
                .combine_first(variacoes["pme"][variacoes["pme"].index < INICIO_PNAD])
                .combine_first(variacoes["pme_antiga"]))
seq_ocupacao = tabela_sequencias(var_ocupacao, lambda m: ATRASO["pnad"] if m >= INICIO_PNAD else ATRASO["pme"])


def _fonte_valida(e, o):
    # a fonte só vale se já tem sinal e o último mês publicado não é velho (uma fonte encerrada, como a PME antiga
    # em 2002, não empresta o sinal congelado enquanto a seguinte ainda não tem história para o ajuste sazonal)
    r = e.loc[o]
    return pd.notna(r["sinal"]) and r["ultimo_mes"] >= o - pd.DateOffset(months=MAX_DEFASAGEM_ESTADO)


vazio = pd.Series({"sinal": np.nan, "fim_sequencia_pub": pd.NaT, "ultimo_mes": pd.NaT})
estado_ocupacao = pd.DataFrame([next((estados[f].loc[o] for f in ("pnad", "pme", "pme_antiga")
                                      if _fonte_valida(estados[f], o)), vazio) for o in origens], index=origens)
fonte_sinal_ocupacao = pd.Series([next((f for f in ("pnad", "pme", "pme_antiga") if _fonte_valida(estados[f], o)),
                                       None) for o in origens], index=origens)

eventos = {"emprego_formal": eventos_caged, "ocupacao": eventos_ocupacao}
tabelas = {
    "emprego_formal": rotulos(eventos_caged, lacunas["emprego_formal"], estados["caged"],
                              variacoes["caged"].index.max(), ATRASO["caged"]),
    "ocupacao": rotulos(eventos_ocupacao, lacunas["ocupacao"], estado_ocupacao, var_ocupacao.index.max(),
                        ATRASO["pnad"]),
}
for t in tabelas.values():
    t["estresse"] = estresse
sequencias_queda = {"emprego_formal": seq_caged, "ocupacao": seq_ocupacao}
episodios = {"emprego_formal": tabela_episodios(variacoes["caged"], seq_caged),
             "ocupacao": tabela_episodios(var_ocupacao, seq_ocupacao)}


# %% 4. Logits e probabilidades na data da leitura
def logit_ridge(x, y, x_atual):
    """Logit com penalidade ridge leve (alpha = 1/n, sem penalizar a constante). Devolve (probabilidade, coeficientes)."""
    x = np.column_stack([np.ones(len(x)), x])
    alpha = np.full(x.shape[1], 1 / len(x))
    alpha[0] = 0
    modelo = sm.GLM(y, x, family=sm.families.Binomial()).fit_regularized(alpha=alpha, L1_wt=0)
    return float(modelo.predict(np.array([[1, *x_atual]]))[0]), np.asarray(modelo.params)


def ajustar(treino, estresse_atual, sinal_atual):
    """As quatro probabilidades para (estresse, sinal) na data, ajustadas nas origens de `treino`. O estresse entra
    padronizado pela média e pelo desvio-padrão do treino."""
    y, sinal = treino["alvo"].to_numpy(float), treino["sinal"].to_numpy(float)
    celula = sinal == sinal_atual
    x = treino["estresse"].to_numpy(float)
    m, dp = x.mean(), x.std()
    z, z_atual = (x - m) / dp, (estresse_atual - m) / dp
    p1, c1 = logit_ridge(z, y, [z_atual])
    p2, c2 = logit_ridge(np.column_stack([z, sinal]), y, [z_atual, sinal_atual])
    probs = {"logit_estresse_flag": p2,
             "frequencia_cond": (y[celula].sum() + y.mean()) / (celula.sum() + 1),  # célula encolhida para a média
             "logit_estresse": p1, "frequencia": y.mean()}
    coefs = {"logit_estresse_flag": dict(zip(("constante", "estresse (padronizado)", "último mês caiu"), c2)),
             "logit_estresse": dict(zip(("constante", "estresse (padronizado)"), c1)),
             "padronizacao": {"media": m, "desvio": dp}}
    return probs, coefs


resultados, coeficientes, treinos = {}, {}, {}
for alvo, tab in tabelas.items():
    treino = tab.loc[(tab.index < HOJE) & tab["disponivel_em"].le(HOJE), ["estresse", "sinal", "alvo", "episodios"]]
    treino = treino.dropna()
    n_ep = len({e for eps in treino["episodios"] for e in eps})
    atual = tab.loc[HOJE]
    if len(treino) < MIN_TREINO or n_ep < MIN_EPISODIOS or treino["alvo"].nunique() < 2 or pd.isna(atual["sinal"]):
        print(f"{ALVOS[alvo]}: amostra insuficiente para estimar na data ({len(treino)} origens, {n_ep} episódios)")
        continue
    probs, coefs = ajustar(treino, atual["estresse"], atual["sinal"])
    trocado, _ = ajustar(treino, atual["estresse"], 1 - atual["sinal"])
    zero, _ = ajustar(treino, 0.0, atual["sinal"])
    treinos[alvo], coeficientes[alvo] = treino, coefs
    resultados[alvo] = {**probs, "estresse": atual["estresse"], "sinal": atual["sinal"], "em_curso": atual["em_curso"],
                        "origens_treino": len(treino), "eventos_treino": int(treino["alvo"].sum()),
                        "episodios_treino": n_ep, "treino_de": treino.index.min(), "treino_ate": treino.index.max(),
                        "modelo_sinal_trocado": trocado["logit_estresse_flag"],
                        "referencia_sinal_trocado": trocado["frequencia_cond"],
                        "modelo_estresse_zero": zero["logit_estresse_flag"]}
resultados = pd.DataFrame(resultados)


# %% 5. Gráficos (só exibidos)
figuras = {}


def _anos(ax, passo=4):
    ax.xaxis.set_major_locator(mdates.YearLocator(passo))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(alpha=0.3)


# Gráfico 1: as séries e os episódios de queda
fig, axs = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
for ax, alvo, s, tit in ((axs[0], "emprego_formal", variacoes["caged"], "Emprego formal (Caged): variação mensal"),
                         (axs[1], "ocupacao", var_ocupacao, "Ocupação (PME antiga, PME e PNAD Contínua): média de 3 "
                                                            "meses da variação mensal")):
    for r in episodios[alvo].itertuples():
        ax.axvspan(r.inicio, r.fim + pd.offsets.MonthEnd(0), color=VERMELHO, alpha=0.18, lw=0)
    ax.plot(s.index, s, color=AZUL, lw=0.9)
    ax.axhline(0, color="black", lw=0.6)
    ax.set_title(tit, fontsize=11, loc="left")
    ax.set_ylabel("%")
    _anos(ax)
for d in ("2002-03-01", INICIO_PNAD):
    axs[1].axvline(pd.Timestamp(d), color=CINZA, ls=":", lw=0.8)
fig.text(0.01, 0.005, "Faixas: episódios de queda (3 meses seguidos ou mais, juntando pausas de até 6 meses). Séries "
         "dessazonalizadas por STL.\nPontilhado: trocas de fonte (PME em 2002, PNAD Contínua em 2015).",
         fontsize=8.5, color="#444")
fig.tight_layout(rect=(0, 0.05, 1, 1))
figuras["series_e_episodios"] = fig
plt.show()

# Gráfico 2: o estresse reconstruído em cada data, com a divulgação dos eventos
fig, ax = plt.subplots(figsize=(10, 4.5))
fim_mes = estresse[estresse.index.is_month_end]
ax.plot(fim_mes.index, fim_mes, color=AZUL, lw=1.1, label="estresse com o que estava publicado no fim de cada mês")
ax.scatter([HOJE], [estresse[HOJE]], color=VERMELHO, s=30, zorder=5, label=f"leitura de {HOJE:%d/%m/%Y}: "
                                                                            f"{br(estresse[HOJE], 2)}")
for alvo, estilo in (("emprego_formal", "-"), ("ocupacao", ":")):
    for i, d in enumerate(eventos[alvo]["divulgacao"]):
        ax.axvline(d, color=CINZA, lw=0.8, ls=estilo,
                   label=(f"primeira detecção de 3 quedas: {ALVOS[alvo].split(' (')[0].lower()}" if i == 0 else None))
ax.axhline(0, color="black", lw=0.6)
ax.set_title("Índice de estresse do termômetro de recessão (média de escores z em 5 blocos)", fontsize=11, loc="left")
ax.legend(fontsize=8.5, frameon=False, loc="upper left")
_anos(ax)
fig.tight_layout()
figuras["estresse"] = fig
plt.show()

# Gráfico 3: o logit estimado na data, como função do estresse, e a leitura de hoje
if len(resultados.columns):
    fig, axs = plt.subplots(1, len(resultados.columns), figsize=(11, 4.6), sharey=True, squeeze=False)
    for ax, alvo in zip(axs[0], resultados.columns):
        c, r, tr = coeficientes[alvo], resultados[alvo], treinos[alvo]
        m, dp = c["padronizacao"]["media"], c["padronizacao"]["desvio"]
        b = list(c["logit_estresse_flag"].values())
        grade = np.linspace(min(tr["estresse"].min(), r["estresse"]) - 0.2,
                            max(tr["estresse"].max(), r["estresse"]) + 0.2, 200)
        for sinal, cor, rot in ((0, AZUL, "último mês não caiu"), (1, VERMELHO, "último mês caiu")):
            p = 1 / (1 + np.exp(-(b[0] + b[1] * (grade - m) / dp + b[2] * sinal)))
            ax.plot(grade, 100 * p, color=cor, lw=1.4, label=f"modelo, {rot}")
            freq = tr.loc[tr["sinal"] == sinal, "alvo"]
            ax.axhline(100 * (freq.sum() + tr["alvo"].mean()) / (len(freq) + 1), color=cor, lw=1.4, ls=(0, (5, 3)),
                       label=f"referência, {rot}")
        ax.scatter([r["estresse"]], [100 * r["logit_estresse_flag"]], color="black", s=35, zorder=5,
                   label=f"hoje: {pct(r['logit_estresse_flag'])}")
        ax.set_title(ALVOS[alvo].split(" (")[0], fontsize=11, loc="left")
        ax.set_xlabel("estresse")
        ax.set_ylim(0, 100)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8, frameon=False, loc="upper left")
    axs[0][0].set_ylabel("probabilidade em 12 meses (%)")
    fig.suptitle(f"Probabilidade de divulgar 3 meses seguidos de queda nos 12 meses após {HOJE:%d/%m/%Y}",
                 fontsize=11, x=0.01, ha="left")
    fig.tight_layout()
    figuras["logit_hoje"] = fig
    plt.show()


# %% 6. Resultados no console
print("\n" + "=" * 100)
print(f"INDICADORES ANTECEDENTES PARA POSSÍVEL QUEDA DO EMPREGO: leitura de {HOJE:%d/%m/%Y}")
print("=" * 100)
print(f"\nEstresse na data: {br(estresse[HOJE], 3)} (blocos abaixo; positivo = mais estresse)")
print(blocos_hoje.round(2).to_string())
print("\nComponentes que mais contribuem para o estresse (z, defasagem de publicação e contribuição):")
sel = pd.concat([componentes_hoje.head(6), componentes_hoje.tail(3)])
print(sel.round(3).to_string())

for alvo in ALVOS:
    print("\n" + "-" * 100)
    print(f"{ALVOS[alvo]}")
    ult = (variacoes["caged"] if alvo == "emprego_formal" else var_ocupacao).iloc[-6:]
    print("Últimas variações publicadas (%, dessazonalizadas): "
          + ", ".join(f"{t:%m/%Y} {br(v, 2)}" for t, v in ult.items()))
    if alvo == "ocupacao":
        print(f"Fonte do sinal do último mês na data: {fonte_sinal_ocupacao[HOJE]}")
    print("Eventos: detecções de 3 quedas seguidas na divulgação (ajuste sazonal de cada safra):")
    ev = eventos[alvo].copy()
    for c in ("inicio", "confirma", "fim"):
        ev[c] = ev[c].dt.strftime("%m/%Y")
    for c in ("divulgacao", "fim_divulgado"):
        ev[c] = ev[c].dt.strftime("%d/%m/%Y")
    print(ev.to_string(index=False))
    if len(lacunas[alvo]):
        lac = lacunas[alvo]["mes"]
        print(f"Meses em que uma detecção não poderia ser vista (janelas sem evento que os contêm ficam fora): "
              f"{len(lac)}, de {lac.min():%m/%Y} a {lac.max():%m/%Y}")
    print("Episódios de queda na série revisada (descritivos):")
    ep = episodios[alvo].copy()
    for c in ("inicio", "fim"):
        ep[c] = ep[c].dt.strftime("%m/%Y")
    ep["divulgacao_3o_mes"] = ep["divulgacao_3o_mes"].dt.strftime("%d/%m/%Y")
    print(ep.round(2).to_string(index=False))
    if alvo not in resultados:
        continue
    r = resultados[alvo]
    print(f"\nNa data: estresse {br(r['estresse'], 3)}, último mês publicado {'caiu' if r['sinal'] else 'não caiu'}"
          f"{'; ATENÇÃO: há episódio em curso nos dados publicados' if r['em_curso'] else ''}.")
    print(f"Amostra de estimação: {r['origens_treino']} origens de {r['treino_de']:%m/%Y} a {r['treino_ate']:%m/%Y}, "
          f"{r['eventos_treino']} com o evento, {r['episodios_treino']} episódios.")
    print("Probabilidade de divulgar 3 meses seguidos de queda nos próximos 12 meses:")
    for m, nome in MODELOS.items():
        print(f"  {nome:70s} {pct(r[m]):>7s}")
    c = coeficientes[alvo]
    print("Coeficientes do modelo (estresse padronizado pela média "
          f"{br(c['padronizacao']['media'], 3)} e desvio {br(c['padronizacao']['desvio'], 3)} do treino): "
          + ", ".join(f"{k} {br(v, 3)}" for k, v in c["logit_estresse_flag"].items()))
    print(f"Com o sinal do último mês trocado: modelo {pct(r['modelo_sinal_trocado'])}, referência "
          f"{pct(r['referencia_sinal_trocado'])}. Com o estresse em zero: modelo {pct(r['modelo_estresse_zero'])}.")

print("\nResumo:")
print(resultados.loc[list(MODELOS) + ["estresse", "sinal", "origens_treino", "episodios_treino"]].to_string())
print("\nVariáveis em memória: brutos (séries baixadas), dados (mensais), estresse (por origem), blocos_hoje,")
print("componentes_hoje, variacoes, eventos (detecções na divulgação), lacunas, episodios e sequencias_queda (série")
print("revisada), tabelas (rótulos e sinal por origem), treinos, resultados, coeficientes e figuras.")
print("\nAtenção: o evento é a detecção de pelo menos três quedas seguidas, sem perda mínima; a ocupação pode terminar")
print("os 12 meses acima do nível inicial mesmo com o evento.")

#----------------------------------------------------------------------------------------------------------------------
#---- Metodologia produzida por Alexandre Ywata - 11 novembro 2026
#----
#---- O texto e o código são material de pesquisa, e não devem ser 
#---- usados ou entendidos como recomendação de investimento.
#----------------------------------------------------------------------------------------------------------------------
