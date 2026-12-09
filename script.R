library(caret)
library(doParallel)
library(ggplot2)
library(tictoc)

rm(list=ls())

set.seed(123)

# Com ambas as comparacoes ativas, executar as quatro combinacoes.
compararCorrelacao <- TRUE
compararPCA <- TRUE
# Escolher a configuracao quando uma comparacao estiver desativada
# e a versao cujos objetos individuais ficam disponiveis no ambiente.
removerCorrelacao <- FALSE
usarPCA <- FALSE
cutoffCorrelacao <- 0.95
varianciaPCAAlvo <- 0.95

# 1. Localizar os arquivos e ordenar os lotes cronologicamente.
arquivos <- list.files(
  path = "Dataset",
  pattern = "^batch[0-9]+\\.dat$",
  full.names = TRUE
)

lotes <- as.integer(sub("^batch([0-9]+)\\.dat$", "\\1", basename(arquivos)))
ordem <- order(lotes)
arquivos <- arquivos[ordem]
lotes <- lotes[ordem]

if (!identical(lotes, seq_len(10))) {
  stop("A pasta Dataset deve conter os arquivos batch1.dat a batch10.dat.")
}

# 2. Carregar cada lote, preservando sua identificacao.
datasets <- setNames(vector("list", length(arquivos)), paste0("batch", lotes))
atributos <- paste0("X", seq_len(128))

for (i in seq_along(arquivos)) {
  linhas <- readLines(arquivos[i], warn = FALSE)
  dados <- strsplit(trimws(linhas), "\\s+")

  # Cada linha deve conter a classe e os 128 atributos em ordem.
  formato_valido <- vapply(dados, function(linha) {
    length(linha) == 129L &&
      linha[1] %in% as.character(1:6) &&
      identical(sub(":.*$", "", linha[-1]), as.character(seq_len(128)))
  }, logical(1))

  if (!all(formato_valido)) {
    stop("Formato inesperado no arquivo: ", arquivos[i])
  }

  y <- as.integer(vapply(dados, `[`, character(1), 1))
  X <- do.call(rbind, lapply(dados, function(linha) {
    as.numeric(sub("^[0-9]+:", "", linha[-1]))
  }))
  colnames(X) <- atributos

  datasets[[i]] <- data.frame(
    BATCH = lotes[i],
    CLASS = factor(y, levels = 1:6),
    X
  )
}

# 3. Mostrar uma descricao simples de cada lote no console.
# BATCH e CLASS sao identificadores; apenas X1 a X128 sao preditores.
for (i in seq_along(datasets)) {
  lote <- datasets[[i]]
  contagem <- table(lote$CLASS)
  distribuicao <- data.frame(
    Classe = names(contagem),
    Amostras = as.integer(contagem),
    Percentual = round(100 * as.integer(contagem) / nrow(lote), 2)
  )

  cat("\n--- Lote", lotes[i], "---\n")
  cat("Amostras:", nrow(lote), "\n")
  cat("Atributos numericos:", length(atributos), "\n")
  cat("Classes presentes:", sum(contagem > 0), "de 6\n")
  cat("Valores ausentes:", sum(is.na(lote)), "\n")
  cat("Distribuicao das classes (percentual em %):\n")
  print(distribuicao, row.names = FALSE)
}

cat("\nTotal de amostras:", sum(vapply(datasets, nrow, integer(1))), "\n")

################################################################################
# 2. ANALISE EXPLORATORIA                                                      #
################################################################################

# Esta uniao serve apenas para descricao e graficos
dados <- do.call(rbind, datasets)
rownames(dados) <- NULL

# 2.1. Inventario da base: contagens e distribuicao das classes.
# Codigos e ordem das caracteristicas conforme a documentacao da UCI:
# https://archive.ics.uci.edu/dataset/224/gas+sensor+array+drift+dataset
nomesGases <- c("Etanol", "Etileno", "Amônia", "Acetaldeído", "Acetona", "Tolueno")
coresGases <- setNames(c("#4477AA", "#EE6677", "#228833", "#CCBB44", "#66CCEE", "#AA3377"),
                       nomesGases)
resumoBase <- data.frame(Amostras = nrow(dados), Classes = nlevels(dados$CLASS),
                         Lotes = length(lotes), Sensores = 16L, AtributosNumericos = length(atributos))
amostrasPorClasse <- data.frame(
  Classe = levels(dados$CLASS), Gas = factor(nomesGases, levels = nomesGases),
  Amostras = as.integer(table(dados$CLASS))
)
amostrasPorClasse$Percentual <- 100 * amostrasPorClasse$Amostras / nrow(dados)
cat("\n--- Inventario da base ---\n")
print(resumoBase, row.names = FALSE)
print(amostrasPorClasse, row.names = FALSE, digits = 5)

# Dicionario dos atributos originais e dos identificadores usados no script.
tiposCaracteristicas <- c("DR", "DR_normalizado", "EMA_subida_0.001", "EMA_subida_0.01",
                          "EMA_subida_0.1", "EMA_recuperacao_0.001", "EMA_recuperacao_0.01",
                          "EMA_recuperacao_0.1")
conteudosCaracteristicas <- c(
  "Variacao da resistencia em relacao a linha de base",
  "Caracteristica de resposta estacionaria normalizada fornecida pela base",
  "Dinamica de subida: EMA com alpha = 0.001",
  "Dinamica de subida: EMA com alpha = 0.01",
  "Dinamica de subida: EMA com alpha = 0.1",
  "Dinamica de recuperacao: EMA com alpha = 0.001",
  "Dinamica de recuperacao: EMA com alpha = 0.01",
  "Dinamica de recuperacao: EMA com alpha = 0.1"
)
dicionarioAtributos <- rbind(
  data.frame(Atributo = c("BATCH", "CLASS"), Tipo = c("Inteiro", "Fator nominal"),
             Papel = c("Identificador temporal", "Classe alvo"), Sensor = NA_integer_,
             Caracteristica = c("Lote", "Gas"),
             Conteudo = c("Lote de origem: 1 a 10", "Gas medido: seis classes, codigos 1 a 6")),
  data.frame(Atributo = atributos, Tipo = "Numerico continuo", Papel = "Preditor",
             Sensor = rep(1:16, each = 8),
             Caracteristica = rep(tiposCaracteristicas, times = 16),
             Conteudo = rep(conteudosCaracteristicas, times = 16))
)

graficoTotalClasses <- ggplot(amostrasPorClasse, aes(x = Gas, y = Amostras, fill = Gas)) +
  geom_col(width = 0.65, show.legend = FALSE) +
  geom_text(aes(label = paste0(format(Amostras, big.mark = ".", decimal.mark = ",", trim = TRUE), "\n(",
                               formatC(Percentual, format = "f", digits = 1, decimal.mark = ","), "%)")),
            vjust = -0.35, size = 3.5) +
  scale_fill_manual(values = coresGases, drop = FALSE) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.17)),
                     labels = function(x) format(x, big.mark = ".", decimal.mark = ",", trim = TRUE)) +
  labs(title = "Número de amostras por classe", x = "Gás", y = "Número de amostras",
       caption = "Fonte: Gas Sensor Array Drift Dataset — UCI.") +
  theme_minimal(base_size = 11) +
  theme(panel.grid.major.x = element_blank(), panel.grid.minor = element_blank())
print(graficoTotalClasses)

# Contagens por lote, incluindo combinacoes sem amostras.
distribuicaoClasses <- as.data.frame(table(
  Lote = factor(dados$BATCH, levels = lotes), Classe = dados$CLASS
))
names(distribuicaoClasses)[3] <- "Amostras"
distribuicaoClasses$Gas <- factor(nomesGases[as.integer(distribuicaoClasses$Classe)],
                                levels = nomesGases)
distribuicaoClasses$Percentual <- with(distribuicaoClasses,
  100 * Amostras / ave(Amostras, Lote, FUN = sum)
)

graficoClasses <- ggplot(distribuicaoClasses,
                        aes(x = Lote, y = Amostras, fill = Gas)) +
  geom_col(position = position_dodge(width = 0.85), width = 0.78) +
  scale_fill_manual(values = coresGases, drop = FALSE) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.05))) +
  labs(title = "Distribuição das classes por lote", x = "Lote", y = "Número de amostras",
       fill = "Gás", caption = "Fonte: Gas Sensor Array Drift Dataset — UCI.") +
  guides(fill = guide_legend(nrow = 2, byrow = TRUE)) +
  theme_minimal(base_size = 11) +
  theme(legend.position = "bottom", panel.grid.major.x = element_blank(),
        panel.grid.minor = element_blank())
print(graficoClasses)

# 2.2. Verificacao de qualidade: interromper antes de ajustar transformacoes
# se houver valores ausentes ou infinitos. Nao ha imputacao automatica.
qualidadeDados <- do.call(rbind, lapply(seq_along(datasets), function(i) {
  X <- as.matrix(datasets[[i]][, atributos, drop = FALSE])
  data.frame(Lote = lotes[i], Ausentes = sum(is.na(X)),
             Infinitos = sum(is.infinite(X)))
}))
print(qualidadeDados, row.names = FALSE)
if (any(qualidadeDados$Ausentes > 0 | qualidadeDados$Infinitos > 0)) {
  stop("Existem valores ausentes ou infinitos; revisar antes de prosseguir.")
}

# 2.3. Estatisticas de todos os atributos nos lotes 1, 5 e 10.
estatisticasAtributos <- do.call(rbind, lapply(c(1, 5, 10), function(b) {
  do.call(rbind, lapply(atributos, function(variavel) {
    valores <- datasets[[paste0("batch", b)]][[variavel]]
    data.frame(Lote = b, Atributo = variavel, Media = mean(valores),
               Mediana = median(valores), DesvioPadrao = sd(valores),
               Minimo = min(valores), Maximo = max(valores))
  }))
}))

# Atributos escolhidos previamente apenas para facilitar a leitura dos graficos.
# A tabela estatisticasAtributos preserva o resumo das 128 variaveis.
atributosExemplo <- c("X1", "X9", "X17", "X25")
print(subset(estatisticasAtributos, Atributo %in% atributosExemplo),
      row.names = FALSE)
dadosBoxplot <- do.call(rbind, lapply(atributosExemplo, function(variavel) {
  data.frame(Lote = factor(dados$BATCH, levels = lotes),
             Atributo = variavel, Valor = dados[[variavel]])
}))
graficoBoxplot <- ggplot(dadosBoxplot, aes(x = Lote, y = Valor)) +
  geom_boxplot(outlier.alpha = 0.15) +
  facet_wrap(~ Atributo, scales = "free_y") +
  labs(title = "Distribuicao dos atributos por lote", x = "Lote", y = "Valor original") +
  theme_minimal()
print(graficoBoxplot)

################################################################################
# 3. PREPARACAO DOS DADOS SEM VAZAMENTO TEMPORAL                                #
################################################################################

# A funcao sera reutilizada em cada rodada das janelas expandida e deslizante.
# Ex.: prepararDados(1:4, 5) ou prepararDados(4, 5).
# A divisao externa preserva a ordem dos lotes de treino e teste.
aplicarPreparacao <- function(preparacao, dados) {
  dados <- predict(
    preparacao$normalizacaoParametros,
    dados[, preparacao$atributosVariaveis, drop = FALSE]
  )
  dados <- dados[, preparacao$atributosSelecionados, drop = FALSE]
  if (!is.null(preparacao$pcaTreinamento)) {
    dados <- as.data.frame(predict(preparacao$pcaTreinamento, newdata = dados))
    dados <- dados[, preparacao$componentesPCA, drop = FALSE]
  }
  dados
}

prepararDados <- function(lotesTreinamento, loteTeste, cutoff = 0.95,
                         removerOutliers = FALSE, removerCorrelacao = TRUE,
                         usarPCA = FALSE, varianciaAlvo = 0.95) {
  if (!is.logical(removerCorrelacao) || length(removerCorrelacao) != 1L ||
      is.na(removerCorrelacao)) {
    stop("removerCorrelacao deve ser TRUE ou FALSE.")
  }
  if (!is.logical(removerOutliers) || length(removerOutliers) != 1L ||
      is.na(removerOutliers)) {
    stop("removerOutliers deve ser TRUE ou FALSE.")
  }
  if (!is.logical(usarPCA) || length(usarPCA) != 1L || is.na(usarPCA)) {
    stop("usarPCA deve ser TRUE ou FALSE.")
  }
  if (!is.numeric(varianciaAlvo) || length(varianciaAlvo) != 1L ||
      !is.finite(varianciaAlvo) || varianciaAlvo <= 0 || varianciaAlvo > 1) {
    stop("varianciaAlvo deve estar no intervalo (0, 1].")
  }
  if (length(lotesTreinamento) == 0L || length(loteTeste) != 1L ||
      any(!lotesTreinamento %in% lotes) || !loteTeste %in% lotes ||
      any(lotesTreinamento >= loteTeste) || anyDuplicated(lotesTreinamento)) {
    stop("Use lotes de treinamento distintos e anteriores ao lote de teste.")
  }


  # 3.1. Divisao cronologica e separacao dos rotulos.
  treino <- do.call(rbind, datasets[paste0("batch", lotesTreinamento)])
  teste <- datasets[[paste0("batch", loteTeste)]]
  dadosTreinamento <- treino[, atributos, drop = FALSE]
  rotulosTreinamento <- treino$CLASS
  rotulosTeste <- teste$CLASS

  # Converter os rótulos para nomes válidos no R
  niveis <- make.names(levels(datasets[[1]]$CLASS))

  rotulosTreinamento <- factor(
    make.names(as.character(rotulosTreinamento)),
    levels = niveis
  )

  rotulosTeste <- factor(
    make.names(as.character(rotulosTeste)),
    levels = niveis
  )

  # 3.2. Remocao de outliers pelo criterio de 1,5 * IQR da aula.
  # Limites estimados apenas no treino, antes da normalizacao.
  # Remover toda linha com pelo menos um atributo fora dos limites.
  # Use removerOutliers = FALSE para comparar sem exclusao posteriormente.
  limitesOutliers <- t(vapply(dadosTreinamento, function(x) {
    quartis <- quantile(x, c(0.25, 0.75), names = FALSE)
    amplitude <- quartis[2] - quartis[1]
    c(Inferior = quartis[1] - 1.5 * amplitude,
      Superior = quartis[2] + 1.5 * amplitude)
  }, numeric(2)))
  indicadoresOutliers <- vapply(atributos, function(variavel) {
    x <- dadosTreinamento[[variavel]]
    x < limitesOutliers[variavel, "Inferior"] |
      x > limitesOutliers[variavel, "Superior"]
  }, logical(nrow(dadosTreinamento)))
  outlierLinhas <- rowSums(indicadoresOutliers) > 0
  resumoOutliers <- data.frame(
    Classe = levels(rotulosTreinamento),
    Amostras = as.integer(table(rotulosTreinamento)),
    ComExtremos = as.integer(table(rotulosTreinamento[outlierLinhas]))
  )
  resumoOutliers$Removidas <- if (removerOutliers) resumoOutliers$ComExtremos else 0L
  resumoOutliers$Restantes <- resumoOutliers$Amostras - resumoOutliers$Removidas

  if (removerOutliers) {
    dadosTreinamento <- dadosTreinamento[!outlierLinhas, , drop = FALSE]
    rotulosTreinamento <- rotulosTreinamento[!outlierLinhas]
    if (nrow(dadosTreinamento) < 2L) {
      stop("A remocao de outliers deixou menos de duas amostras no treino.")
    }
    classesEliminadas <- resumoOutliers$Classe[
      resumoOutliers$Amostras > 0 & resumoOutliers$Restantes == 0
    ]
    if (length(classesEliminadas) > 0L) {
      warning("Classes sem amostras apos remover outliers: ",
              paste(classesEliminadas, collapse = ", "))
    }
  }

  # Remover niveis sem amostras somente no treino, apos o filtro de outliers.
  # O teste preserva os seis niveis para avaliar todas as classes.
  rotulosTreinamento <- droplevels(rotulosTreinamento)

  # 3.3. Remover atributos constantes no treino antes do escore-Z.
  desvios <- vapply(dadosTreinamento, sd, numeric(1))
  atributosConstantes <- names(desvios)[desvios == 0]
  atributosVariaveis <- setdiff(atributos, atributosConstantes)
  if (length(atributosVariaveis) < 2L) {
    stop("Treinamento com menos de dois atributos variaveis.")
  }
  dadosTreinamento <- dadosTreinamento[, atributosVariaveis, drop = FALSE]

  # 3.4. Normalizacao Z-Score: ajustar no treino e aplicar em ambos.
  normalizacaoParametros <- preProcess(dadosTreinamento,
                                       method = c("center", "scale"))
  dadosTreinamento <- predict(normalizacaoParametros, dadosTreinamento)

  # 3.5. Selecao por correlacao estimada exclusivamente no treino.
  dadosCorrelacao <- NULL
  atributosCorrelacionados <- character(0)
  if (removerCorrelacao) {
    dadosCorrelacao <- cor(dadosTreinamento)
    indicesCorrelacaoForte <- findCorrelation(dadosCorrelacao, cutoff = cutoff)
    atributosCorrelacionados <- colnames(dadosCorrelacao)[indicesCorrelacaoForte]
  }
  atributosSelecionados <- setdiff(atributosVariaveis, atributosCorrelacionados)
  dadosTreinamento <- dadosTreinamento[, atributosSelecionados, drop = FALSE]

  # A PCA do modelo recebe apenas o treino, ja padronizado e, se aplicavel, filtrado.
  pcaTreinamento <- NULL
  componentesPCA <- character(0)
  varianciaPCARetida <- NA_real_
  if (usarPCA) {
    pcaTreinamento <- prcomp(dadosTreinamento, center = FALSE, scale. = FALSE)
    variancias <- pcaTreinamento$sdev^2
    acumulada <- cumsum(variancias) / sum(variancias)
    acumulada[length(acumulada)] <- 1
    numeroComponentes <- which(acumulada >= varianciaAlvo)[1L]
    componentesPCA <- colnames(pcaTreinamento$rotation)[seq_len(numeroComponentes)]
    varianciaPCARetida <- acumulada[numeroComponentes]
    dadosTreinamento <- as.data.frame(pcaTreinamento$x[, componentesPCA, drop = FALSE])
  }

  # Nao aplicar reamostragem de classes nesta etapa.
  # As contagens documentam o desbalanceamento para a escolha dos modelos.
  # Alguns lotes nao possuem a classe 6. Reamostragem nao recupera uma classe
  # ausente no treino
  preparados <- list(dadosTreinamento = dadosTreinamento,
       rotulosTreinamento = rotulosTreinamento, rotulosTeste = rotulosTeste,
       normalizacaoParametros = normalizacaoParametros,
       atributosVariaveis = atributosVariaveis,
       atributosConstantes = atributosConstantes,
       atributosCorrelacionados = atributosCorrelacionados,
       atributosSelecionados = atributosSelecionados,
       pcaTreinamento = pcaTreinamento, componentesPCA = componentesPCA,
       varianciaPCARetida = varianciaPCARetida,
       dadosCorrelacao = dadosCorrelacao, limitesOutliers = limitesOutliers,
       resumoOutliers = resumoOutliers, outlierLinhas = outlierLinhas,
       removerOutliers = removerOutliers, removerCorrelacao = removerCorrelacao,
       lotesTreinamento = lotesTreinamento, loteTeste = loteTeste)
  preparados$dadosTeste <- aplicarPreparacao(preparados, teste)
  preparados
}

# Primeira rodada: Lote 1 para treino e Lote 2 para teste.
preparacao <- prepararDados(lotesTreinamento = 1, loteTeste = 2,
                           removerOutliers = FALSE, cutoff = cutoffCorrelacao,
                           removerCorrelacao = removerCorrelacao,
                           usarPCA = usarPCA, varianciaAlvo = varianciaPCAAlvo)
dadosTreinamento <- preparacao$dadosTreinamento
rotulosTreinamento <- preparacao$rotulosTreinamento
dadosTeste <- preparacao$dadosTeste
rotulosTeste <- preparacao$rotulosTeste

cat("\n--- Preparacao: treino no Lote 1, teste no Lote 2 ---\n")
cat("Distribuicao das classes no treino:\n")
print(table(rotulosTreinamento))
cat("Distribuicao das classes no teste:\n")
print(table(rotulosTeste))
cat("Resumo de outliers no treino (antes e depois da remocao):\n")
print(preparacao$resumoOutliers, row.names = FALSE)
cat("Total de amostras removidas:", sum(preparacao$resumoOutliers$Removidas), "\n")
cat("Atributos constantes removidos:\n")
print(preparacao$atributosConstantes)
cat("Remocao por correlacao:", if (removerCorrelacao) "ativada" else "desativada", "\n")
cat("Atributos removidos por correlacao:\n")
print(preparacao$atributosCorrelacionados)
cat("Preditores finais:", ncol(dadosTreinamento), "\n")
if (usarPCA) {
  cat("Variancia retida pela PCA:", 100 * preparacao$varianciaPCARetida, "%\n")
}
cat("Resumo normalizado do treino (primeiros atributos):\n")
print(summary(dadosTreinamento[, seq_len(min(4, ncol(dadosTreinamento))), drop = FALSE]))
cat("Resumo normalizado do teste (primeiros atributos):\n")
print(summary(dadosTeste[, seq_len(min(4, ncol(dadosTeste))), drop = FALSE]))

# 3.6. PCA: resumo textual do deslocamento temporal.
# Ajustar eixos, medias e escalas exclusivamente no Lote 1 e projetar os demais.
# Esta PCA nao altera os dados preparados para os futuros classificadores.
desviosPCA <- vapply(datasets[["batch1"]][, atributos, drop = FALSE], sd, numeric(1))
atributosPCA <- atributos[desviosPCA > 0]
pcaParametros <- prcomp(datasets[["batch1"]][, atributosPCA, drop = FALSE],
                       center = TRUE, scale. = TRUE)
projecoes <- predict(pcaParametros, newdata = dados[, atributosPCA, drop = FALSE])
dadosPCA <- data.frame(Lote = factor(dados$BATCH, levels = lotes),
                       Classe = dados$CLASS,
                       PC1 = projecoes[, 1], PC2 = projecoes[, 2])
varianciaPCA <- 100 * pcaParametros$sdev^2 / sum(pcaParametros$sdev^2)

resumoPCA <- do.call(rbind, lapply(lotes, function(b) {
  projecaoLote <- dadosPCA[dadosPCA$Lote == b, ]
  data.frame(Lote = b, MediaPC1 = mean(projecaoLote$PC1),
             DesvioPC1 = sd(projecaoLote$PC1),
             MediaPC2 = mean(projecaoLote$PC2),
             DesvioPC2 = sd(projecaoLote$PC2))
}))

cat("\n--- Resumo da PCA (referencia: Lote 1) ---\n")
cat(sprintf("PC1 explica %.2f%% e PC2 explica %.2f%% da variancia do Lote 1.\n",
            varianciaPCA[1], varianciaPCA[2]))
cat(sprintf("Juntos, os dois eixos representam %.2f%% da variancia do Lote 1.\n",
            sum(varianciaPCA[1:2])))
cat("Medias e desvios das projecoes de cada lote nesses mesmos eixos:\n")
print(resumoPCA, digits = 4, row.names = FALSE)


################################################################################
# 4. TREINAMENTO                                                                #
################################################################################
executarExperimento <- function(removerCorrelacao, usarPCA = FALSE) {
  rotuloCorrelacao <- if (removerCorrelacao) "Com filtro por correlacao" else "Sem filtro por correlacao"
  rotuloPCA <- if (usarPCA) "com PCA" else "sem PCA"
  rotuloPreparacao <- paste(rotuloCorrelacao, rotuloPCA, sep = ", ")
  cat("\n===", rotuloPreparacao, "===\n")

  prepararRodada <- function(lotesTreinamento, loteTeste) {
    prepararDados(lotesTreinamento, loteTeste, cutoff = cutoffCorrelacao,
                  removerCorrelacao = removerCorrelacao, usarPCA = usarPCA,
                  varianciaAlvo = varianciaPCAAlvo)
  }

  iteracoesExpandida <- 1:9
  iteracoesDeslizante <- 1:9
  iteracoesMLP <- 500
  arvoresRF <- 500

  # Reamostragem interna do caret. O lote de teste fica fora da busca.
  paramsTreinamento <- trainControl(
    method = "cv",
    number = 10,
    summaryFunction = multiClassSummary,
    classProbs = TRUE,
    allowParallel = TRUE
  )

  treinarModelo <- function(preparados, metodo, estrategia, lotesTreinamento) {
    argumentos <- list(
      x = preparados$dadosTreinamento,
      y = preparados$rotulosTreinamento,
      trControl = paramsTreinamento,
      method = metodo,
      metric = "Mean_Sensitivity",
      tuneLength = 10
    )

    if (metodo == "mlp") {
      argumentos$maxit <- iteracoesMLP
    } else if (metodo == "rf") {
      argumentos$ntree <- arvoresRF
    } else {
      stop("Metodo de treinamento nao reconhecido: ", metodo)
    }

    # Reiniciar a semente antes de cada ajuste, inclusive em cada janela.
    set.seed(123)
    tic(paste(estrategia, toupper(metodo), "treino", max(lotesTreinamento)))
    modelo <- do.call(caret::train, argumentos)
    toc()
    modelo
  }

  avaliarModelo <- function(modelo, dadosTeste, rotulosTeste, nomeModelo,
                             loteTeste, lotesTreinamento, estrategia) {
    # A RF pode desempatar votos aleatoriamente, inclusive ao prever.
    set.seed(123)
    predicao <- factor(as.character(predict(modelo, dadosTeste)), levels = levels(rotulosTeste))
    stopifnot(!anyNA(predicao), length(predicao) == length(rotulosTeste))
    matriz <- confusionMatrix(predicao, rotulosTeste)
    metricas <- extrairMetricas(matriz, nomeModelo, loteTeste, lotesTreinamento, estrategia)
    metricas$Preditores <- ncol(dadosTeste)
    list(
      iteracao = loteTeste - 1L, predicao = predicao, matConf = matriz, modelo = modelo,
      metricas = metricas
    )
  }

  #Experimento de referência
  # Ajustar o pre-processamento e os dois modelos uma unica vez no Lote 1.
  # Nos lotes futuros, apenas aplicar as transformacoes e realizar predicoes.
  print("Experimento de referencia: treino fixo no Lote 1")
  preparacaoReferencia <- prepararRodada(1, 2)

  mlp.referencia <- treinarModelo(preparacaoReferencia, "mlp", "Referencia", 1L)
  rf.referencia <- treinarModelo(preparacaoReferencia, "rf", "Referencia", 1L)

  resultadosMlpReferencia <- vector("list", 9)
  resultadosRfReferencia <- vector("list", 9)
  metricasReferencia <- list()
  niveisReferencia <- levels(preparacaoReferencia$rotulosTeste)

  # Medias macro calculadas sobre as classes presentes no lote de teste.
  # Uma classe presente, mas nunca predita, recebe F1 e sensibilidade iguais a zero.
  # Classes sem amostras reais permanecem na matriz, mas nao entram nessas medias.
  extrairMetricas <- function(matrizConfusao, modelo, loteTeste,
                              lotesTreinamento = 1L, estrategia = "Referencia") {
    matriz <- as.matrix(matrizConfusao$table)
    verdadeirosPositivos <- diag(matriz)
    amostrasReais <- colSums(matriz)
    amostrasPreditas <- rowSums(matriz)
    presentes <- amostrasReais > 0
    f1 <- 2 * verdadeirosPositivos[presentes] /
      (amostrasReais[presentes] + amostrasPreditas[presentes])
    sensibilidade <- verdadeirosPositivos[presentes] / amostrasReais[presentes]

    data.frame(
      Estrategia = estrategia, Modelo = modelo,
      LotesTreino = paste(lotesTreinamento, collapse = "+"), LoteTeste = loteTeste,
      AmostrasTeste = sum(matriz), ClassesTeste = sum(presentes),
      Acuracia = unname(matrizConfusao$overall["Accuracy"]),
      F1Macro = mean(f1), SensibilidadeMacro = mean(sensibilidade)
    )
  }

  for (loteTeste in 2:10) {
    cat("Referencia: avaliando Lote", loteTeste, "sem retreinamento\n")
    loteReferencia <- datasets[[paste0("batch", loteTeste)]]
    dadosTesteReferencia <- aplicarPreparacao(preparacaoReferencia, loteReferencia)
    rotulosTesteReferencia <- factor(
      make.names(as.character(loteReferencia$CLASS)), levels = niveisReferencia
    )
    iReferencia <- loteTeste - 1L
    resultadosMlpReferencia[[iReferencia]] <- avaliarModelo(
      mlp.referencia, dadosTesteReferencia, rotulosTesteReferencia, "MLP", loteTeste, 1L, "Referencia"
    )
    resultadosRfReferencia[[iReferencia]] <- avaliarModelo(
      rf.referencia, dadosTesteReferencia, rotulosTesteReferencia, "RF", loteTeste, 1L, "Referencia"
    )
    metricasReferencia[[iReferencia]] <- rbind(
      resultadosMlpReferencia[[iReferencia]]$metricas,
      resultadosRfReferencia[[iReferencia]]$metricas
    )
  }
  metricasReferencia <- do.call(rbind, metricasReferencia)
  rownames(metricasReferencia) <- NULL
  cat("\n--- Metricas do experimento de referencia ---\n")
  print(metricasReferencia, row.names = FALSE)

  # Comparar a evolucao das tres metricas, mantendo escala comum entre os modelos.
  dadosGraficoReferencia <- do.call(rbind, lapply(
    c("Acuracia", "F1Macro", "SensibilidadeMacro"), function(metrica) {
      data.frame(Modelo = metricasReferencia$Modelo,
                 LoteTeste = metricasReferencia$LoteTeste,
                 Metrica = metrica, Valor = metricasReferencia[[metrica]])
    }
  ))
  graficoReferencia <- ggplot(
    dadosGraficoReferencia, aes(x = LoteTeste, y = Valor, color = Modelo)
  ) +
    geom_line(linewidth = 0.8) +
    geom_point(size = 2) +
    facet_wrap(~ Metrica, ncol = 1) +
    scale_x_continuous(breaks = 2:10) +
    scale_y_continuous(limits = c(0, 1), labels = function(x) paste0(100 * x, "%")) +
    labs(title = "Referencia: modelos fixos treinados no Lote 1",
         subtitle = paste(rotuloPreparacao, "| Treino fixo no lote 1"),
         x = "Lote de teste", y = "Desempenho", color = "Modelo") +
    theme_minimal()
  print(graficoReferencia)

  #Treinamento por janela expandida
  resultadosMlpJanExp <- list()
  resultadosRfJanExp <- list()
  metricasJanExp <- vector("list", 9)

  print("Treinamento por janela expandida")
  for (i in iteracoesExpandida){
    print(sprintf("Iteracao %d",i))
    dadosJanExp <- prepararRodada(1:i, i + 1L)
    mlp.modelo <- treinarModelo(dadosJanExp, "mlp", "Expandida", 1:i)
    rf.modelo <- treinarModelo(dadosJanExp, "rf", "Expandida", 1:i)
    resultadosMlpJanExp[[i]] <- avaliarModelo(
      mlp.modelo, dadosJanExp$dadosTeste, dadosJanExp$rotulosTeste, "MLP", i + 1L, 1:i, "Expandida"
    )
    resultadosRfJanExp[[i]] <- avaliarModelo(
      rf.modelo, dadosJanExp$dadosTeste, dadosJanExp$rotulosTeste, "RF", i + 1L, 1:i, "Expandida"
    )
    metricasJanExp[[i]] <- rbind(
      resultadosMlpJanExp[[i]]$metricas, resultadosRfJanExp[[i]]$metricas
    )
    print("")
  }
  metricasJanExp <- do.call(rbind, metricasJanExp)
  rownames(metricasJanExp) <- NULL
  print("Fim do treinamento por janela expandida")

  #Treinamento por janela deslizante
  resultadosMlpJanDesl <- list()
  resultadosRfJanDesl <- list()
  metricasJanDesl <- vector("list", 9)

  print("Treinamento por janela deslizante")
  for (i in iteracoesDeslizante){
    print(sprintf("Iteracao %d",i))
    dadosJanDesl <- prepararRodada(i, i + 1L)
    mlp.modelo <- treinarModelo(dadosJanDesl, "mlp", "Deslizante", i)
    rf.modelo <- treinarModelo(dadosJanDesl, "rf", "Deslizante", i)
    resultadosMlpJanDesl[[i]] <- avaliarModelo(
      mlp.modelo, dadosJanDesl$dadosTeste, dadosJanDesl$rotulosTeste, "MLP", i + 1L, i, "Deslizante"
    )
    resultadosRfJanDesl[[i]] <- avaliarModelo(
      rf.modelo, dadosJanDesl$dadosTeste, dadosJanDesl$rotulosTeste, "RF", i + 1L, i, "Deslizante"
    )
    metricasJanDesl[[i]] <- rbind(
      resultadosMlpJanDesl[[i]]$metricas, resultadosRfJanDesl[[i]]$metricas
    )
    print("")
  }
  metricasJanDesl <- do.call(rbind, metricasJanDesl)
  rownames(metricasJanDesl) <- NULL
  print("Fim do treinamento por janela deslizante")

  ################################################################################
  # 5. AVALIACAO FINAL E COMPARACAO DAS ESTRATEGIAS                               #
  ################################################################################
  metricasFinais <- rbind(metricasReferencia, metricasJanExp, metricasJanDesl)
  rownames(metricasFinais) <- NULL
  nomesMetricas <- c("Acuracia", "F1Macro", "SensibilidadeMacro")
  valoresMetricas <- as.matrix(metricasFinais[, nomesMetricas])
  stopifnot(nrow(metricasFinais) == 54L,
            all(is.finite(valoresMetricas)),
            all(valoresMetricas >= 0 & valoresMetricas <= 1))
  cat("\n--- Resultados finais por lote ---\n")
  print(metricasFinais, row.names = FALSE)

  # Media simples: cada um dos nove lotes tem o mesmo peso neste resumo.
  resumoFinal <- aggregate(
    metricasFinais[, nomesMetricas],
    by = metricasFinais[, c("Estrategia", "Modelo")], FUN = mean
  )
  cat("\n--- Medias das metricas entre os nove lotes ---\n")
  print(resumoFinal, row.names = FALSE)

  dadosGraficoFinal <- do.call(rbind, lapply(nomesMetricas, function(metrica) {
    data.frame(Estrategia = metricasFinais$Estrategia,
               Modelo = metricasFinais$Modelo, LoteTeste = metricasFinais$LoteTeste,
               Metrica = metrica, Valor = metricasFinais[[metrica]])
  }))
  dadosGraficoFinal$Estrategia <- factor(
    dadosGraficoFinal$Estrategia, levels = c("Referencia", "Expandida", "Deslizante")
  )
  graficoComparacao <- ggplot(
    dadosGraficoFinal,
    aes(x = LoteTeste, y = Valor, color = Estrategia, linetype = Estrategia)
  ) +
    geom_line(linewidth = 0.8) +
    geom_point(size = 1.8) +
    facet_grid(Metrica ~ Modelo) +
    scale_x_continuous(breaks = 2:10) +
    scale_y_continuous(limits = c(0, 1), labels = function(x) paste0(100 * x, "%")) +
    labs(title = "Comparacao temporal das estrategias de treinamento",
         subtitle = paste(rotuloPreparacao, "| Busca interna com 10 folds"),
         x = "Lote de teste", y = "Desempenho", color = "Estrategia", linetype = "Estrategia") +
    theme_minimal() +
    theme(legend.position = "bottom")
  print(graficoComparacao)

  # Organizar as matrizes no ambiente do R para consulta posterior.
  matrizesFinais <- lapply(list(
    Referencia_MLP = resultadosMlpReferencia, Referencia_RF = resultadosRfReferencia,
    Expandida_MLP = resultadosMlpJanExp, Expandida_RF = resultadosRfJanExp,
    Deslizante_MLP = resultadosMlpJanDesl, Deslizante_RF = resultadosRfJanDesl
  ), function(resultados) {
    setNames(lapply(resultados, function(resultado) resultado$matConf$table),
             paste0("Lote", 2:10))
  })
  cat("\nExperimento completo concluido. Resultados disponiveis no ambiente do R.\n")

  list(
    metricasReferencia = metricasReferencia, metricasJanExp = metricasJanExp,
    metricasJanDesl = metricasJanDesl, metricasFinais = metricasFinais,
    resumoFinal = resumoFinal, matrizesFinais = matrizesFinais,
    graficoReferencia = graficoReferencia, graficoComparacao = graficoComparacao,
    resultadosMlpReferencia = resultadosMlpReferencia, resultadosRfReferencia = resultadosRfReferencia,
    resultadosMlpJanExp = resultadosMlpJanExp, resultadosRfJanExp = resultadosRfJanExp,
    resultadosMlpJanDesl = resultadosMlpJanDesl, resultadosRfJanDesl = resultadosRfJanDesl
  )
}

################################################################################
# 6. COMPARACAO DOS PRE-PROCESSAMENTOS                                          #
################################################################################
resumirCorrelacao <- function(metricas) {
  grupos <- unique(metricas[, c("Estrategia", "Modelo")])
  do.call(rbind, lapply(seq_len(nrow(grupos)), function(i) {
    grupo <- metricas[metricas$Estrategia == grupos$Estrategia[i] &
                       metricas$Modelo == grupos$Modelo[i], ]
    do.call(rbind, lapply(c("Acuracia", "F1Macro", "SensibilidadeMacro"), function(metrica) {
      valores <- grupo[[metrica]]
      data.frame(Estrategia = grupos$Estrategia[i], Modelo = grupos$Modelo[i],
                 Metrica = metrica, Media = mean(valores), PiorValor = min(valores),
                 PiorLote = grupo$LoteTeste[which.min(valores)])
    }))
  }))
}

compararMetricasCorrelacao <- function(comRemocao, semRemocao) {
  # Exigir os mesmos modelos, estrategias, lotes e amostras nas duas versoes.
  chaves <- c("Estrategia", "Modelo", "LoteTeste")
  pareados <- merge(comRemocao[, c(chaves, "AmostrasTeste")],
                    semRemocao[, c(chaves, "AmostrasTeste")], by = chaves)
  stopifnot(nrow(pareados) == nrow(comRemocao), nrow(pareados) == nrow(semRemocao),
            all(pareados$AmostrasTeste.x == pareados$AmostrasTeste.y))
  merge(resumirCorrelacao(comRemocao), resumirCorrelacao(semRemocao),
        by = c("Estrategia", "Modelo", "Metrica"),
        suffixes = c("ComRemocao", "SemRemocao"))
}

opcoes <- list(compararCorrelacao, compararPCA, removerCorrelacao, usarPCA)
stopifnot(all(vapply(opcoes, function(opcao) {
  is.logical(opcao) && length(opcao) == 1L && !is.na(opcao)
}, logical(1))))

nomePreparacao <- function(correlacao, pca) {
  paste(ifelse(correlacao, "ComFiltro", "SemFiltro"),
        ifelse(pca, "ComPCA", "SemPCA"), sep = "_")
}

configuracoes <- expand.grid(
  Correlacao = if (compararCorrelacao) c(FALSE, TRUE) else removerCorrelacao,
  PCA = if (compararPCA) c(FALSE, TRUE) else usarPCA
)
configuracoes$PreProcessamento <- nomePreparacao(configuracoes$Correlacao, configuracoes$PCA)

# O caret distribui os ajustes internos entre os workers. As condicoes externas
# rodam em sequencia e compartilham o mesmo cluster.
numeroCores <- parallel::detectCores(logical = FALSE)
if (is.na(numeroCores) || numeroCores < 1L) numeroCores <- 1L
numeroWorkers <- max(1L, min(10L, numeroCores - 1L))
clusters <- parallel::makePSOCKcluster(numeroWorkers)
resultadosPorPreProcessamento <- tryCatch({
  doParallel::registerDoParallel(clusters)
  setNames(lapply(seq_len(nrow(configuracoes)), function(i) {
    executarExperimento(configuracoes$Correlacao[i], configuracoes$PCA[i])
  }), configuracoes$PreProcessamento)
}, finally = {
  foreach::registerDoSEQ()
  parallel::stopCluster(clusters)
})

metricasPreProcessamentos <- do.call(rbind, lapply(seq_len(nrow(configuracoes)), function(i) {
  metricas <- resultadosPorPreProcessamento[[i]]$metricasFinais
  cbind(configuracoes[rep(i, nrow(metricas)), , drop = FALSE], metricas)
}))
rownames(metricasPreProcessamentos) <- NULL

comparativoPreProcessamentos <- do.call(rbind, lapply(seq_len(nrow(configuracoes)), function(i) {
  resumo <- resumirCorrelacao(resultadosPorPreProcessamento[[i]]$metricasFinais)
  cbind(configuracoes[rep(i, nrow(resumo)), , drop = FALSE], resumo)
}))
rownames(comparativoPreProcessamentos) <- NULL
cat("\n=== COMPARATIVO ENTRE PRE-PROCESSAMENTOS (ESCALA 0 A 1) ===\n")
print(comparativoPreProcessamentos, row.names = FALSE)

# Preservar o comparativo por correlacao para a opcao de PCA selecionada.
comparacoesCorrelacao <- if (compararCorrelacao) c(TRUE, FALSE) else removerCorrelacao
resultadosPorCorrelacao <- setNames(
  resultadosPorPreProcessamento[nomePreparacao(comparacoesCorrelacao, usarPCA)],
  ifelse(comparacoesCorrelacao, "ComRemocao", "SemRemocao")
)

if (compararCorrelacao) {
  comparativoCorrelacao <- compararMetricasCorrelacao(
    resultadosPorCorrelacao$ComRemocao$metricasFinais,
    resultadosPorCorrelacao$SemRemocao$metricasFinais
  )
  comparativoMedias <- with(comparativoCorrelacao, data.frame(
    Estrategia, Modelo, Metrica,
    ComRemocao_pct = round(100 * MediaComRemocao, 2),
    SemRemocao_pct = round(100 * MediaSemRemocao, 2),
    GanhoSemRemocao_pp = round(100 * (MediaSemRemocao - MediaComRemocao), 2)
  ))
  comparativoPioresLotes <- with(comparativoCorrelacao, data.frame(
    Estrategia, Modelo, Metrica,
    ComRemocao_pct = round(100 * PiorValorComRemocao, 2), LoteCom = PiorLoteComRemocao,
    SemRemocao_pct = round(100 * PiorValorSemRemocao, 2), LoteSem = PiorLoteSemRemocao,
    GanhoSemRemocao_pp = round(100 * (PiorValorSemRemocao - PiorValorComRemocao), 2)
  ))
  cat("\n=== COMPARATIVO: MEDIAS ENTRE OS NOVE LOTES (EM %) ===\n")
  print(comparativoMedias, row.names = FALSE)
  cat("\n=== COMPARATIVO: PIOR LOTE DE CADA VERSAO (EM %) ===\n")
  print(comparativoPioresLotes, row.names = FALSE)
  cat("Ganho positivo em p.p. indica melhora ao desativar a remocao.\n")
  cat("Em caso de empate no pior valor, e mostrado o primeiro lote correspondente.\n")
}

# Manter os nomes anteriores acessiveis no ambiente para a versao selecionada.
chaveSelecionada <- nomePreparacao(removerCorrelacao, usarPCA)
invisible(list2env(resultadosPorPreProcessamento[[chaveSelecionada]], envir = environment()))
