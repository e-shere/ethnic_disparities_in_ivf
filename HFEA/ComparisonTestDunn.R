library(multcomp)
library(FSA)
library(rcompanion)
library(modelsummary)
library(openxlsx)
library(readxl)
library(dplyr)
library(tidyverse)
library(broom)

#### Create data load and format function ####
dataLoad <- function(fileName, sheetName) {
  allData <- read_xlsx(path = fileName, sheet = sheetName)
  allDataFrame <- data.frame(allData)
  names(allDataFrame) <- gsub("\\.", "", names(allDataFrame))
  return(allDataFrame)
}

# Set working directory
wd <- r"(redacted)"
setwd(wd)

dataAll <- dataLoad("Model data v0.2.xlsx", "Model data")

# Set working directory
wd <- r"(redacted)"
setwd(wd)

dataAll <- dataAll %>%
  filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated")

dataBMI <- dataAll %>%
  filter(CycleYear >= 2022 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50)

dataAllFunding <- dataAll 

dataAllImplantation <- dataAll %>% filter(dataAll$ImplantationRate != "NULL" & dataAll$ImplantationRate >= 0)
dataAllImplantation$ImpRateCategory <- "NULL"
dataAllImplantation$ImpRateCategory[dataAllImplantation$ImplantationRate == 0] <- "No implant"
dataAllImplantation$ImpRateCategory[dataAllImplantation$ImplantationRate > 0 & 
                                      dataAllImplantation$ImplantationRate < 1] <- "Partial implant"
dataAllImplantation$ImpRateCategory[dataAllImplantation$ImplantationRate >= 1] <- "Full implant"

IVFData <- dataAll %>%
  filter(ICSIindicator == 0 & EggsCollected > 0 & FertilisationRate <= 1)

ICSIData <- dataAll %>%
  filter(ICSIindicator == 1 & EggsCollected > 0 & FertilisationRate <= 1)

MaturationRateICSI <- dataAll %>%
  filter(ICSIindicator == 1)

dataAll$EthnicityGroupingRef <- relevel(factor(dataAll$EthnicityGrouping), ref = 'White')
dataBMI$EthnicityGroupingRef <- relevel(factor(dataBMI$EthnicityGrouping), ref = 'White')
IVFData$EthnicityGroupingRef <- relevel(factor(IVFData$EthnicityGrouping), ref = "White")
ICSIData$EthnicityGroupingRef <- relevel(factor(ICSIData$EthnicityGrouping), ref = "White")
dataAllFunding$EthnicityGroupingRef <- relevel(factor(dataAllFunding$EthnicityGrouping), ref = "White")
dataAllImplantation$EthnicityGroupingRef <- relevel(factor(dataAllImplantation$EthnicityGrouping), ref = "White")
MaturationRateICSI$EthnicityGroupingRef <- relevel(factor(MaturationRateICSI$EthnicityGrouping), ref = "White")

dataAll$EthnicityGrouping <- factor(dataAll$EthnicityGrouping)
dataBMI$EthnicityGrouping <- factor(dataBMI$EthnicityGrouping)
dataAllFunding$EthnicityGrouping <- factor(dataAllFunding$EthnicityGrouping)
IVFData$EthnicityGrouping <- factor(IVFData$EthnicityGrouping)
ICSIData$EthnicityGrouping <- factor(ICSIData$EthnicityGrouping)
dataAllImplantation$EthnicityGrouping <- factor(dataAllImplantation$EthnicityGrouping)
MaturationRateICSI$EthnicityGrouping <- factor(MaturationRateICSI$EthnicityGrouping)

dataBMI$PatientBMI = as.numeric(as.character(dataBMI$PatientBMI))

#### Age ####
ageANOVA <- aov(PatientAge ~ EthnicityGroupingRef, data = dataAll)
ageDunnett <- glht(ageANOVA, linfct = mcp(EthnicityGroupingRef = "Dunnett"))

ageANOVAdf <- tidy(ageANOVA)
ageANOVAdf$p.value[ageANOVAdf$p.value == 0] <- "< 2.2e-16"
ageDunnettdf <- tidy(ageDunnett)
ageDunnettdf$adj.p.value[ageDunnettdf$adj.p.value == 0] <- "< 2.2e-16"

#### BMI ####
BMIKruskal <- kruskal.test(PatientBMI ~ EthnicityGroupingRef, data = dataBMI)
BMIDunn <- dunnTest(PatientBMI ~ EthnicityGroupingRef, 
                              data = dataBMI,
                              method = "holm")
BMIKruskaldf <- tidy(BMIKruskal)
BMIDunndf <- as.data.frame(BMIDunn$res)

BMIDunndf <- BMIDunndf[ BMIDunndf$Comparison %in% 
                          paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

BMIDunndf$P.adj <- p.adjust(BMIDunndf$P.unadj, method = "holm")


#### Funding ####
fundingTable <- table(dataAllFunding$EthnicityGrouping, dataAllFunding$FundingSource)
fundingChiSquared <- chisq.test(fundingTable)
fundingPostHoc <- pairwiseNominalIndependence(fundingTable, 
                                              method = "holm",
                                              fisher = FALSE,
                                              gtest  = FALSE)
fundingChiSquareddf <- tidy(fundingChiSquared)
fundingPostHocdf <- as.data.frame(fundingPostHoc)

fundingPostHocdf <- fundingPostHocdf[ fundingPostHocdf$Comparison %in% 
                                        paste0(c("Black","East/Other Asian", "South Asian"), " : White"),  ]

# fundingPostHocdf$p.adj.Fisher <- p.adjust(fundingPostHocdf$p.Fisher, method = "holm")
# fundingPostHocdf$p.adj.Gtest <- p.adjust(fundingPostHocdf$p.Gtest, method = "holm")
fundingPostHocdf$p.adj.Chisq <- p.adjust(fundingPostHocdf$p.Chisq, method = "holm")

#### Egg Col ####
EggColKruskal <- kruskal.test(EggsCollected ~ EthnicityGroupingRef, data = dataAll)
EggColDunn <- dunnTest(EggsCollected ~ EthnicityGroupingRef, 
                                 data = dataAll,
                                 method = "holm")
EggColKruskaldf <- tidy(EggColKruskal)
EggColDunndf <- as.data.frame(EggColDunn$res)

EggColDunndf <- EggColDunndf[ EggColDunndf$Comparison %in% 
                                paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

EggColDunndf$P.adj <- p.adjust(EggColDunndf$P.unadj, method = "holm")


#### Eggs Mixed IVF ####
EggsMixedIVFKruskal <- kruskal.test(EggsMixed ~ EthnicityGroupingRef, data = IVFData)
EggsMixedIVFDunn <- dunnTest(as.numeric(EggsMixed) ~ EthnicityGroupingRef, 
                                       data = IVFData,
                                       method = "holm")
EggsMixedIVFKruskaldf <- tidy(EggsMixedIVFKruskal)
EggsMixedIVFDunndf <- as.data.frame(EggsMixedIVFDunn$res)

EggsMixedIVFDunndf <- EggsMixedIVFDunndf[ EggsMixedIVFDunndf$Comparison %in% 
                                            paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

EggsMixedIVFDunndf$P.adj <- p.adjust(EggsMixedIVFDunndf$P.unadj, method = "holm")

#### Eggs Mixed ICSI ####
EggsMixedICSIKruskal <- kruskal.test(EggsMixed ~ EthnicityGroupingRef, data = ICSIData)
EggsMixedICSIDunn <- dunnTest(as.numeric(EggsMixed) ~ EthnicityGroupingRef, 
                                        data = ICSIData,
                                        method = "holm")
EggsMixedICSIKruskaldf <- tidy(EggsMixedICSIKruskal)
EggsMixedICSIDunndf <- as.data.frame(EggsMixedICSIDunn$res)

EggsMixedICSIDunndf <- EggsMixedICSIDunndf[ EggsMixedICSIDunndf$Comparison %in% 
                                              paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

EggsMixedICSIDunndf$P.adj <- p.adjust(EggsMixedICSIDunndf$P.unadj, method = "holm")

#### Embryos Created ####
EmbryosCreatedKruskal <- kruskal.test(EmbryosCreated ~ EthnicityGroupingRef, data = dataAll)
EmbryosCreatedDunn <- dunnTest(as.numeric(EmbryosCreated) ~ EthnicityGroupingRef, 
                                         data = dataAll,
                                         method = "holm")
EmbryosCreatedKruskaldf <- tidy(EmbryosCreatedKruskal)
EmbryosCreatedDunndf <- as.data.frame(EmbryosCreatedDunn$res)

EmbryosCreatedDunndf <- EmbryosCreatedDunndf[ EmbryosCreatedDunndf$Comparison %in% 
                                                paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

EmbryosCreatedDunndf$P.adj <- p.adjust(EmbryosCreatedDunndf$P.unadj, method = "holm")

#### Embryos Transferred ####
EmbryosTransferredKruskal <- kruskal.test(EmbryosTransferred ~ EthnicityGroupingRef, 
                                          data = dataAll)
EmbryosTransferredDunn <- dunnTest(as.numeric(EmbryosTransferred) ~ EthnicityGroupingRef, 
                                             data = dataAll,
                                             method = "holm")
EmbryosTransferredKruskaldf <- tidy(EmbryosTransferredKruskal)
EmbryosTransferredDunndf <- as.data.frame(EmbryosTransferredDunn$res)

EmbryosTransferredDunndf <- EmbryosTransferredDunndf[ EmbryosTransferredDunndf$Comparison %in% 
                                                        paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

EmbryosTransferredDunndf$P.adj <- p.adjust(EmbryosTransferredDunndf$P.unadj, method = "holm")

#### IVF/ICSI ####
treatmentTable <- table(dataAll$EthnicityGroupingRef, dataAll$ICSIindicator)
treatmentChiSquared <- chisq.test(treatmentTable)
treatmentPostHoc <- pairwiseNominalIndependence(treatmentTable,
                                                method = "holm",
                                                fisher = FALSE,
                                                gtest  = FALSE)
treatmentChiSquareddf <- tidy(treatmentChiSquared)
treatmentPostHocdf <- as.data.frame(treatmentPostHoc)

treatmentPostHocdf <- treatmentPostHocdf[ treatmentPostHocdf$Comparison %in% 
                                            paste0("White : ", c("Black","East/Other Asian", "South Asian")),  ]

# treatmentPostHocdf$p.adj.Fisher <- p.adjust(treatmentPostHocdf$p.Fisher, method = "holm")
# treatmentPostHocdf$p.adj.Gtest <- p.adjust(treatmentPostHocdf$p.Gtest, method = "holm")
treatmentPostHocdf$p.adj.Chisq <- p.adjust(treatmentPostHocdf$p.Chisq, method = "holm")

#### Implantation rate #### 
implantationTable <- table(dataAllImplantation$EthnicityGrouping, dataAllImplantation$ImpRateCategory)
implantationChiSquared <- chisq.test(implantationTable)

implantationPostHoc <- pairwiseNominalIndependence(implantationTable,
                                              method = "holm",
                                              fisher = FALSE,
                                              gtest  = FALSE)
implantationChiSquareddf <- tidy(implantationChiSquared)
implantationPostHocdf <- as.data.frame(implantationPostHoc)

implantationPostHocdf <- implantationPostHocdf[ implantationPostHocdf$Comparison %in% 
                                        paste0(c("Black","East/Other Asian", "South Asian"), " : White"),  ]

# implantationPostHocdf$p.adj.Fisher <- p.adjust(implantationPostHocdf$p.Fisher, method = "holm")
# implantationPostHocdf$p.adj.Gtest <- p.adjust(implantationPostHocdf$p.Gtest, method = "holm")
implantationPostHocdf$p.adj.Chisq <- p.adjust(implantationPostHocdf$p.Chisq, method = "holm")

#### Birth rate #### 
birthRateTable <- table(dataAll$EthnicityGrouping, dataAll$LiveBirth)
birthRateChiSquared <- chisq.test(birthRateTable)

birthRatePostHoc <- pairwiseNominalIndependence(birthRateTable,
                                                   method = "holm",
                                                   fisher = FALSE,
                                                   gtest  = FALSE)
birthRateChiSquareddf <- tidy(birthRateChiSquared)
birthRatePostHocdf <- as.data.frame(birthRatePostHoc)

birthRatePostHocdf <- birthRatePostHocdf[ birthRatePostHocdf$Comparison %in% 
                                                  paste0(c("Black","East/Other Asian", "South Asian"), " : White"),  ]

birthRatePostHocdf$p.adj.Chisq <- p.adjust(birthRatePostHocdf$p.Chisq, method = "holm")

#### Pregnancy rate #### 
pregnancyRateTable <- table(dataAll$EthnicityGrouping, dataAll$PregnancyRecorded)
pregnancyRateChiSquared <- chisq.test(pregnancyRateTable)

pregnancyRatePostHoc <- pairwiseNominalIndependence(pregnancyRateTable,
                                                method = "holm",
                                                fisher = FALSE,
                                                gtest  = FALSE)
pregnancyRateChiSquareddf <- tidy(pregnancyRateChiSquared)
pregnancyRatePostHocdf <- as.data.frame(pregnancyRatePostHoc)

pregnancyRatePostHocdf <- pregnancyRatePostHocdf[ pregnancyRatePostHocdf$Comparison %in% 
                                            paste0(c("Black","East/Other Asian", "South Asian"), " : White"),  ]

pregnancyRatePostHocdf$p.adj.Chisq <- p.adjust(pregnancyRatePostHocdf$p.Chisq, method = "holm")

#### Miscarriage rate #### 
miscarriageRateTable <- table(dataAll$EthnicityGrouping, dataAll$Miscarriage)
miscarriageRateChiSquared <- chisq.test(miscarriageRateTable)

miscarriageRatePostHoc <- pairwiseNominalIndependence(miscarriageRateTable,
                                                    method = "holm",
                                                    fisher = FALSE,
                                                    gtest  = FALSE)
miscarriageRateChiSquareddf <- tidy(miscarriageRateChiSquared)
miscarriageRatePostHocdf <- as.data.frame(miscarriageRatePostHoc)

miscarriageRatePostHocdf <- miscarriageRatePostHocdf[ miscarriageRatePostHocdf$Comparison %in% 
                                                    paste0(c("Black","East/Other Asian", "South Asian"), " : White"),  ]

miscarriageRatePostHocdf$p.adj.Chisq <- p.adjust(miscarriageRatePostHocdf$p.Chisq, method = "holm")

#### multPreg rate #### 
multPregRateTable <- table(dataAll$EthnicityGrouping, dataAll$MultiplePregnancy)
multPregRateChiSquared <- chisq.test(multPregRateTable)

multPregRatePostHoc <- pairwiseNominalIndependence(multPregRateTable,
                                                      method = "holm",
                                                      fisher = FALSE,
                                                      gtest  = FALSE)
multPregRateChiSquareddf <- tidy(multPregRateChiSquared)
multPregRatePostHocdf <- as.data.frame(multPregRatePostHoc)

multPregRatePostHocdf <- multPregRatePostHocdf[ multPregRatePostHocdf$Comparison %in% 
                                                        paste0(c("Black","East/Other Asian", "South Asian"), " : White"),  ]

multPregRatePostHocdf$p.adj.Chisq <- p.adjust(multPregRatePostHocdf$p.Chisq, method = "holm")

#### Fertilisation Rate IVF ####
FertRateIVFKruskal <- kruskal.test(FertilisationRate ~ EthnicityGroupingRef, data = IVFData)
FertRateIVFDunn <- dunnTest(as.numeric(FertilisationRate) ~ EthnicityGroupingRef, 
                             data = IVFData,
                             method = "holm")
FertRateIVFKruskaldf <- tidy(FertRateIVFKruskal)
FertRateIVFDunndf <- as.data.frame(FertRateIVFDunn$res)

FertRateIVFDunndf <- FertRateIVFDunndf[ FertRateIVFDunndf$Comparison %in% 
                                            paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

FertRateIVFDunndf$P.adj <- p.adjust(FertRateIVFDunndf$P.unadj, method = "holm")

#### Fertilisation Rate ICSI ####
FertRateICSIKruskal <- kruskal.test(FertilisationRateMixing ~ EthnicityGroupingRef, data = ICSIData)
FertRateICSIDunn <- dunnTest(as.numeric(FertilisationRateMixing) ~ EthnicityGroupingRef, 
                            data = ICSIData,
                            method = "holm")
FertRateICSIKruskaldf <- tidy(FertRateICSIKruskal)
FertRateICSIDunndf <- as.data.frame(FertRateICSIDunn$res)

FertRateICSIDunndf <- FertRateICSIDunndf[ FertRateICSIDunndf$Comparison %in% 
                                          paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

FertRateICSIDunndf$P.adj <- p.adjust(FertRateICSIDunndf$P.unadj, method = "holm")

#### Maturation rate ICSI ####
MaturationRateICSIKruskal <- kruskal.test(MaturationRate ~ EthnicityGroupingRef, data = MaturationRateICSI)
MaturationRateICSIDunn <- dunnTest(as.numeric(MaturationRate) ~ EthnicityGroupingRef, 
                            data = MaturationRateICSI,
                            method = "holm")
MaturationRateICSIKruskaldf <- tidy(MaturationRateICSIKruskal)
MaturationRateICSIDunndf <- as.data.frame(MaturationRateICSIDunn$res)

MaturationRateICSIDunndf <- MaturationRateICSIDunndf[ MaturationRateICSIDunndf$Comparison %in% 
                                          paste0(c("Black","East/Other Asian", "South Asian"), " - White"), ]

MaturationRateICSIDunndf$P.adj <- p.adjust(MaturationRateICSIDunndf$P.unadj, method = "holm")

#### Write to CSV ####
comparisonList <- list("AgeANOVA" = ageANOVAdf,
                       "AgeDunnett" = ageDunnettdf,
                       "BMIKruskal" = BMIKruskaldf,
                       "BMIDunn" = BMIDunndf,
                       "FundingChiSquared" = fundingChiSquareddf,
                       "FundingHolm" = fundingPostHocdf,
                       "EggsColKruskal" = EggColKruskaldf,
                       "EggColDunn" = EggColDunndf,
                       "EggsMixedIVFKruskal" = EggsMixedIVFKruskaldf,
                       "EggsMixedIVFDunn" = EggsMixedIVFDunndf,
                       "EggsMixedICSIKruskal" = EggsMixedICSIKruskaldf,
                       "EggsMixedICSIDunn" = EggsMixedICSIDunndf,
                       "EmbryosCreatedKruskal" = EmbryosCreatedKruskaldf,
                       "EmbryosCreatedDunn" = EmbryosCreatedDunndf,
                       "EmbryosTransferredKruskal" = EmbryosTransferredKruskaldf,
                       "EmbryosTransferredDunn" = EmbryosTransferredDunndf,
                       "IVFICSIChiSquared" = treatmentChiSquareddf,
                       "IVFICSIHolm" = treatmentPostHocdf,
                       "ImplantationRateChiSquared" = implantationChiSquareddf,
                       "ImplantationRateHolm" = implantationPostHocdf,
                       "BirthRateChiSquared" = birthRateChiSquareddf,
                       "BirthRateHolm" = birthRatePostHocdf,
                       "PregnancyRateChiSquared" = pregnancyRateChiSquareddf,
                       "PregnancyRateHolm" = pregnancyRatePostHocdf,
                       "MiscarriageRateChiSquared" = miscarriageRateChiSquareddf,
                       "MiscarriageRateHolm" = miscarriageRatePostHocdf,
                       "MultiplePreganancyChiSquared" = multPregRateChiSquareddf,
                       "MultiplePreganancyRateHolm" = multPregRatePostHocdf,
                       "FertilisationRateIVFKruskal" = FertRateIVFKruskaldf,
                       "FertilisationRateIVFDunn" = FertRateIVFDunndf,
                       "FertilisationRateICSIKruskal" = FertRateICSIKruskaldf,
                       "FertilisationRateICSIDunn" = FertRateICSIDunndf,
                       "MaturationRateICSIKruskal" = MaturationRateICSIKruskaldf,
                       "MaturationRateICSIDunn" = MaturationRateICSIDunndf)

write.xlsx(comparisonList, 
           file = "ComparisonsDunnTest.xlsx")