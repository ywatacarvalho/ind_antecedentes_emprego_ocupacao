# Indicadores Antecedentes para Possível Queda de Emprego

Replicação dos resultados principais do artigo "Indicadores Antecedentes para Possível Queda de Emprego" (Alexandre Ywata, 11/12/2026).

O artigo estima a probabilidade de o Brasil ter, nos 12 meses seguintes, uma queda do emprego que dure vários meses. O evento é a divulgação do terceiro mês seguido de queda da série dessazonalizada. Os alvos são dois:

- **emprego formal:** o estoque do Caged;
- **ocupação:** a PME antiga de 1991 a 2002, a PME de 2002 a 2014 e a PNAD Contínua a partir de 2015, emendadas.

O modelo é um logit com dois regressores:

- o índice de estresse do termômetro de recessão, montado em cada data só com o que estava publicado;
- o sinal de que o último mês publicado caiu.

A referência é a frequência histórica dado esse sinal.

## Arquivos

| Arquivo | Conteúdo |
|---|---|
| `nota_queda_emprego.pdf` | O artigo |
| `quando_o_emprego_cai.py` | Script autocontido: baixa os dados, monta o índice, estima os logits e calcula as probabilidades |
| `README.md` | Este guia |

## Como rodar

O script precisa de Python 3.10 ou mais novo e das bibliotecas pandas, numpy, statsmodels, matplotlib e requests. Todas vêm com o Anaconda. Fora dele, instale com:

```
pip install pandas numpy statsmodels matplotlib requests
```

No Spyder, abra o arquivo e rode tudo (F5) ou célula por célula (`# %%`, Ctrl+Enter). Fora do Spyder:

```
python quando_o_emprego_cai.py
```

O script não grava nenhum arquivo:

- os gráficos são só exibidos;
- as tabelas ficam como DataFrames no explorador de variáveis;
- os resultados são impressos no console.

Leva de 3 a 6 minutos: de 1 a 3 para baixar os dados, conforme as APIs, e 2 a 3 para reconstruir o estresse e refazer o ajuste sazonal em cada data. No Spyder, rodar de novo a célula 1 baixa só as séries que faltaram. Para baixar tudo outra vez, apague `brutos` com `del brutos`.

### Data da leitura

Por padrão, o script usa tudo o que já foi publicado até o dia em que roda. Para cortar os dados numa data, troque a linha no começo do arquivo:

```python
DATA_FIM = "2026-12-11"   # None = tudo o que já saiu
```

As APIs devolvem dados revisados, não as versões de cada data. Uma data passada mostra o que se veria com os dados de hoje até aquela data, não exatamente o que se via naquele dia.

## O que o script faz

1. **Baixa os dados** de APIs públicas sem chave de acesso:
   - BCB (SGS e expectativas Focus);
   - IBGE (SIDRA: PNAD Contínua, PME e demais séries do índice);
   - FRED, Cboe (VIX), Ipeadata (EMBI+) e BCRP (EMBIG).
2. **Monta o índice de estresse** (27 componentes em 5 blocos, escores z em janela móvel de 60 meses). Em cada fim de mês desde 1995 e na data da leitura, o índice é reconstruído só com o que estava publicado naquele dia. Numa data no meio do mês, as séries diárias de média mensal entram pela média dos últimos 22 dias úteis.
3. **Mede as quedas do emprego e da ocupação:**
   - a variação mensal dessazonalizada vem de um STL robusto; nas pesquisas domiciliares, usa a média de 3 meses;
   - acha as sequências de 3 meses ou mais de queda e junta as separadas por até 6 meses num episódio;
   - monta, para cada origem, o rótulo: a confirmação de uma sequência é divulgada nos 12 meses seguintes;
   - o sinal do último mês usa o ajuste sazonal refeito só com o que estava publicado em cada origem;
   - ficam fora da estimação as origens com uma sequência de queda recente nos dados publicados.
4. **Estima, na data da leitura,** só com os desfechos já conhecidos naquela data:
   - o logit do estresse e do sinal do último mês, com penalidade ridge leve;
   - a frequência histórica dado o sinal.

   Calcula também duas leituras auxiliares:
   - a probabilidade com o sinal do último mês trocado;
   - a probabilidade com o estresse em zero.
5. **Desenha três gráficos:**
   - as séries e os episódios de queda;
   - o estresse em cada data;
   - o logit estimado como função do estresse, com a leitura do dia.

## O que fica em memória

| Variável | Conteúdo |
|---|---|
| `brutos`, `dados` | Séries baixadas (originais e mensais) |
| `estresse` | Índice de estresse em cada origem, com o que estava publicado |
| `blocos_hoje`, `componentes_hoje` | Blocos e componentes do estresse na data, com a contribuição de cada um |
| `variacoes`, `episodios`, `sequencias_queda` | Variações dessazonalizadas e episódios de queda (dados revisados) |
| `tabelas` | Por alvo: rótulo, sinal do último mês, episódio em curso e estresse em cada origem |
| `treinos`, `coeficientes`, `resultados` | Amostra de estimação, coeficientes e probabilidades na data |
| `figuras` | Os gráficos |

## Resultados do artigo (11/12/2026)

| | Emprego formal (Caged) | Ocupação |
|---|---|---|
| Modelo (logit do estresse e do sinal do último mês) | 49,0% | 71,7% |
| Referência (frequência histórica dado o último mês) | 16,3% | 59,6% |

O estresse na data era 0,756. Rodado com `DATA_FIM = "2026-12-11"`, o script deve dar números próximos a esses. As diferenças vêm de revisões nas séries publicadas depois dessa data.

## O que não está no script

Estes resultados do artigo não estão no script:

- a avaliação fora da amostra (tempo real, deixando um episódio de fora, intervalos por bootstrap);
- a comparação com outros preditores;
- a densidade do mês de início da queda;
- o painel de setores.

Eles exigem reestimar o modelo em cada origem desde 2000 e estão descritos no artigo.

## Limitações

- Os rótulos usam dados revisados. O sinal do último mês e o estresse são reconstruídos com o que estava publicado.
- As defasagens de divulgação são suposições constantes: 35 dias para Caged e PNAD Contínua e 30 dias para a PME.
- A emenda da ocupação junta pesquisas diferentes: a PME cobre 6 regiões metropolitanas e a PNAD Contínua, o país.
- Há poucos episódios nacionais, e os intervalos de confiança dos ganhos sobre a referência incluem zero. O artigo discute esse ponto.

O texto e o código são material de pesquisa, e não devem ser usados ou entendidos como recomendação de investimento.
