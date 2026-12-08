# Trabalho-final-computacao-aplicada

O arquivo principal do relatorio e `relatorio.tex`, na raiz do projeto.
As figuras da base sao encontradas por caminhos relativos definidos com
`\graphicspath{{Figuras/base_dados/}}`. Para usar no Overleaf, envie
`relatorio.tex` e a pasta `Figuras/` preservando os nomes e subpastas, e selecione
`relatorio.tex` como documento principal. Compile a partir da raiz do projeto.
As duas figuras ja estao inseridas na secao Base de dados, junto do texto do
relatorio. A bibliografia permanece incorporada no
proprio arquivo LaTeX.


```r
source("script.R")
```

O script carrega os dez lotes em ordem temporal, mostra resumos no console e
gera graficos de distribuicao de classes e boxplots. A PCA apresenta
um resumo textual no console, com variancia explicada e medias e desvios por lote.
As tabelas
`distribuicaoClasses`, `qualidadeDados` e `estatisticasAtributos` ficam no ambiente.
O inventario da Secao 2 do relatorio tambem esta nos objetos `resumoBase`,
`amostrasPorClasse` e `dicionarioAtributos`. O dicionario identifica os 128
atributos numericos, a classe alvo e o identificador de lote, incluindo sensor
e caracteristica de origem conforme a documentacao da UCI.
Os graficos do ggplot2 ficam nos objetos `graficoTotalClasses` (total por gas),
`graficoClasses` (classes por lote) e `graficoBoxplot`,
permitindo exibi-los novamente com `print()`. A tabela da PCA fica em `resumoPCA`.

As figuras da base foram exportadas uma vez, em PNG de 300 dpi, para
`Figuras/base_dados/`, junto das tabelas de contagem e do dicionario em CSV.
O script principal continua sem exportacao automatica. Para essa secao do
relatorio, use os dois graficos de barras; os boxplots e a PCA pertencem a
analise posterior dos atributos.

A primeira preparacao usa o Lote 1 para treino e o Lote 2 para teste. Apenas
`X1` a `X128` entram como preditores; `BATCH` e `CLASS` ficam separados.
O escore-Z, a identificacao de atributos constantes e a selecao por correlacao
sao ajustados somente no treino. A remocao de outliers esta desativada por padrao.
Quando ativada, uma amostra de treino e removida se algum atributo estiver fora
dos limites de 1,5 IQR estimados no proprio treino. Os rotulos correspondentes
tambem sao removidos; o teste permanece intacto. Nao ha
reamostragem de classes nesta etapa.

Para preparar outras rodadas temporais, reutilize a funcao:

```r
expandida <- prepararDados(lotesTreinamento = 1:4, loteTeste = 5)
deslizante <- prepararDados(lotesTreinamento = 4, loteTeste = 5)
# Para comparar posteriormente sem remover outliers:
semRemocao <- prepararDados(1, 2, removerOutliers = FALSE)
```

A PCA e exclusivamente exploratoria: e ajustada no Lote 1 e aplicada aos demais,
sem substituir os atributos dos classificadores.

O experimento de referencia treina MLP e Random Forest exclusivamente no Lote 1
e avalia os mesmos modelos nos Lotes 2 a 10. Normalizacao e selecao de atributos
tambem permanecem fixas, ajustadas no Lote 1. As matrizes de confusao ficam em
`resultadosMlpReferencia` e `resultadosRfReferencia`; as metricas, em
`metricasReferencia`; e o grafico, em `graficoReferencia`.

F1 Macro e sensibilidade Macro
sao calculados sobre as classes presentes no lote de teste, preservando as seis
classes na matriz de confusao.

O script executa o experimento completo: referencia, nove rodadas de janela
expandida e nove de janela deslizante, para MLP e Random Forest. Sao mantidas
500 iteracoes na MLP e 500 arvores na RF. A normalizacao e a selecao de atributos sao
reajustadas apenas no treino de cada rodada adaptativa.

O treinamento usa `method = "none"`, sem validacao cruzada e sem busca
automatica de hiperparametros. A MLP usa uma camada oculta
com 5 neuronios; a RF usa `mtry = floor(sqrt(p))`, onde `p` e o numero de atributos
selecionados no treino da rodada. Essas configuracoes sao fixadas sem consultar
os lotes de teste. A avaliacao temporal nos lotes futuros continua sendo feita.

A secao 5 compara as tres estrategias nos mesmos lotes e com as mesmas metricas.
`metricasFinais` contem as 54 avaliacoes (3 estrategias x 2 modelos x 9 lotes),
`resumoFinal` contem as medias simples entre lotes e `graficoComparacao` apresenta
a evolucao temporal por modelo. `matrizesFinais` organiza as matrizes de confusao
por estrategia, modelo e lote.

Os resultados ficam apenas no ambiente do R e os graficos sao exibidos no
RStudio. O script nao salva nem carrega arquivos de resultados ou progresso.
Cada execucao realiza novamente todos os treinamentos. Os arquivos gerados em
execucoes anteriores permanecem na pasta `Resultados/`.

Para testar o efeito da selecao por correlacao, ajuste no inicio do script:

```r
compararCorrelacao <- TRUE
removerCorrelacao <- FALSE
cutoffCorrelacao <- 0.95
```

Com `compararCorrelacao = TRUE`, sao executados os dois experimentos completos:
com e sem remocao por correlacao. O console mostra, por estrategia, modelo e
metrica, a media entre os nove lotes e o pior valor com o lote correspondente.
Os valores sao apresentados em porcentagem; o ganho da versao sem remocao,
em pontos percentuais. O pior lote pode ser diferente entre as versoes.

`comparativoMedias`, `comparativoPioresLotes` e `comparativoCorrelacao` ficam no
ambiente. `resultadosPorCorrelacao$ComRemocao` e
`resultadosPorCorrelacao$SemRemocao` preservam as tabelas, modelos, matrizes e
graficos de cada versao. Os nomes anteriores, como `metricasFinais`, apontam
para a versao escolhida por `removerCorrelacao`.

Para executar somente uma versao, use `compararCorrelacao = FALSE` e escolha
`removerCorrelacao = TRUE` (remover) ou `FALSE` (preservar). A normalizacao e a
remocao de atributos constantes no treino continuam em ambas as versoes.
Os lotes, sementes e demais hiperparametros seguem a mesma regra; na RF,
`mtry` continua sendo calculado a partir da quantidade de atributos da versao.
A comparacao completa realiza 76 treinamentos e 108 avaliacoes e leva mais
tempo do que executar apenas uma versao. Nao ha K-fold nem salvamento automatico.
