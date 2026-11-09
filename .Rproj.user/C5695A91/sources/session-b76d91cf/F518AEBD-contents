rm(list=ls())

# Bibliotecas instaladas
suppressPackageStartupMessages({
  
})

arquivos <- list.files(
  path = "Dataset/",
  pattern = "\\.dat$",
  full.names = TRUE
)

datasets <- list()

#Carregar datasets
for (i in seq_along(arquivos)) {
  
  dados <- readLines(arquivos[i])
  
  dados <- strsplit(dados, "\\s+")
  
  y <- as.numeric(sapply(dados, `[`, 1))
  
  X <- do.call(rbind, lapply(dados, function(linha) {
    as.numeric(sub("^[0-9]+:", "", linha[-1]))
  }))
  
  X <- as.data.frame(X)
  
  datasets[[i]] <- data.frame(CLASS = y, X)
  
  datasets[[i]]$CLASS = factor(datasets[[i]]$CLASS)
}

str(datasets[[1]])
summary(datasets[[1]])