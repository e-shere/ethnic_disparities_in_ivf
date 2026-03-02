library(dplyr)
library(tidyverse)
library(DescTools)
library(openxlsx)
library(readxl)

# Set working directory
wd <- r"(redacted)"
setwd(wd)

dataAll <- dataLoad("Model data v0.2.xlsx", "Model data") 

# Set working directory
wd <- r"(redacted)"
setwd(wd)

dataBMI <- dataAll %>%
  filter(
    CycleYear >= 2022 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50
  )

dataIVFEggCol <- dataAll %>%
  filter(
    ICSIindicator == 0
  )

dataICSIEggCol <- dataAll %>%
  filter(
    ICSIindicator == 1
  )

dataIVFEggMixed <- dataAll %>%
  filter(
    ICSIindicator == 0 & EggsMixed > 0 & FertilisationRate <= 1
  )

dataICSIEggMixed <- dataAll %>%
  filter(
    ICSIindicator == 1 & EggsMixed > 0 & FertilisationRate <= 1
  )

BMIstat <- dataBMI %>%
  group_by(EthnicityGrouping) %>%
  summarise(Min = min(na.omit(as.numeric(PatientBMI))),
            Median = median(na.omit(as.numeric(PatientBMI))),
            Mean = mean(na.omit(as.numeric(PatientBMI))),
            SD = sd(na.omit(as.numeric(PatientBMI))),
            Max = max(na.omit(as.numeric(PatientBMI))),
            as_tibble_row(quantile(na.omit(as.numeric(PatientBMI)))),
            N = n()) %>%
  ungroup() %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = "Total", dataBMI, 
                      Min = min(na.omit(as.numeric(PatientBMI))),
                      Median = median(na.omit(as.numeric(PatientBMI))),
                      Mean = mean(na.omit(as.numeric(PatientBMI))),
                      SD = sd(na.omit(as.numeric(PatientBMI))),
                      Max = max(na.omit(as.numeric(PatientBMI))),
                      as_tibble_row(quantile(na.omit(as.numeric(PatientBMI)))),
                      N = n()
                      )
            )

Agestat <- dataAll %>%
  group_by(EthnicityGrouping) %>%
  summarise(Min = min(na.omit(as.numeric(PatientAge))),
            Median = median(na.omit(as.numeric(PatientAge))),
            Mean = mean(na.omit(as.numeric(PatientAge))),
            SD = sd(na.omit(as.numeric(PatientAge))),
            Max = max(na.omit(as.numeric(PatientAge))),
            as_tibble_row(quantile(na.omit(as.numeric(PatientAge)))),
            N = n()) %>%
  ungroup() %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = "Total", dataAll, 
                      Min = min(na.omit(as.numeric(PatientAge))),
                      Median = median(na.omit(as.numeric(PatientAge))),
                      Mean = mean(na.omit(as.numeric(PatientAge))),
                      SD = sd(na.omit(as.numeric(PatientAge))),
                      Max = max(na.omit(as.numeric(PatientAge))),
                      as_tibble_row(quantile(na.omit(as.numeric(PatientAge)))),
                      N = n()
  )
  )

EggColstat <- dataAll %>%
  group_by(EthnicityGrouping) %>%
  summarise(Min = min(na.omit(as.numeric(EggsCollected))),
            Median = median(na.omit(as.numeric(EggsCollected))),
            Mean = mean(na.omit(as.numeric(EggsCollected))),
            SD = sd(na.omit(as.numeric(EggsCollected))),
            Max = max(na.omit(as.numeric(EggsCollected))),
            as_tibble_row(quantile(na.omit(as.numeric(EggsCollected)))),
            N = n()) %>%
  ungroup() %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = "Total", dataAll, 
                      Min = min(na.omit(as.numeric(EggsCollected))),
                      Median = median(na.omit(as.numeric(EggsCollected))),
                      Mean = mean(na.omit(as.numeric(EggsCollected))),
                      SD = sd(na.omit(as.numeric(EggsCollected))),
                      Max = max(na.omit(as.numeric(EggsCollected))),
                      as_tibble_row(quantile(na.omit(as.numeric(EggsCollected)))),
                      N = n()
  )
  )

# EggMixedstat <- dataAll %>%
#   group_by(EthnicityGrouping) %>%
#   summarise(Min = min(na.omit(as.numeric(EggsMixed))),
#             Median = median(na.omit(as.numeric(EggsMixed))),
#             Mean = mean(na.omit(as.numeric(EggsMixed))),
#             SD = sd(na.omit(as.numeric(EggsMixed))),
#             Max = max(na.omit(as.numeric(EggsMixed))),
#             as_tibble_row(quantile(na.omit(as.numeric(EggsMixed)))),
#             N = n()) %>%
#   ungroup() %>%
#   mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
#   bind_rows(summarise(EthnicityGrouping = "Total", dataAll, 
#                       Min = min(na.omit(as.numeric(EggsMixed))),
#                       Median = median(na.omit(as.numeric(EggsMixed))),
#                       Mean = mean(na.omit(as.numeric(EggsMixed))),
#                       SD = sd(na.omit(as.numeric(EggsMixed))),
#                       Max = max(na.omit(as.numeric(EggsMixed))),
#                       as_tibble_row(quantile(na.omit(as.numeric(EggsMixed)))),
#                       N = n()
#   )
#   )

EggMixedstatIVF <- dataIVFEggMixed %>%
  group_by(EthnicityGrouping) %>%
  summarise(Min = min(na.omit(as.numeric(EggsMixed))),
            Median = median(na.omit(as.numeric(EggsMixed))),
            Mean = mean(na.omit(as.numeric(EggsMixed))),
            SD = sd(na.omit(as.numeric(EggsMixed))),
            Max = max(na.omit(as.numeric(EggsMixed))),
            as_tibble_row(quantile(na.omit(as.numeric(EggsMixed)))),
            N = n()) %>%
  ungroup() %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = "Total", dataIVFEggMixed, 
                      Min = min(na.omit(as.numeric(EggsMixed))),
                      Median = median(na.omit(as.numeric(EggsMixed))),
                      Mean = mean(na.omit(as.numeric(EggsMixed))),
                      SD = sd(na.omit(as.numeric(EggsMixed))),
                      Max = max(na.omit(as.numeric(EggsMixed))),
                      as_tibble_row(quantile(na.omit(as.numeric(EggsMixed)))),
                      N = n()
  )
  )
  
EggMixedstatICSI <- dataICSIEggMixed %>%
    group_by(EthnicityGrouping) %>%
    summarise(Min = min(na.omit(as.numeric(EggsMixed))),
              Median = median(na.omit(as.numeric(EggsMixed))),
              Mean = mean(na.omit(as.numeric(EggsMixed))),
              SD = sd(na.omit(as.numeric(EggsMixed))),
              Max = max(na.omit(as.numeric(EggsMixed))),
              as_tibble_row(quantile(na.omit(as.numeric(EggsMixed)))),
              N = n()) %>%
    ungroup() %>%
    mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
    bind_rows(summarise(EthnicityGrouping = "Total", dataICSIEggMixed, 
                        Min = min(na.omit(as.numeric(EggsMixed))),
                        Median = median(na.omit(as.numeric(EggsMixed))),
                        Mean = mean(na.omit(as.numeric(EggsMixed))),
                        SD = sd(na.omit(as.numeric(EggsMixed))),
                        Max = max(na.omit(as.numeric(EggsMixed))),
                        as_tibble_row(quantile(na.omit(as.numeric(EggsMixed)))),
                        N = n()
    )
    )

EmbryosDevelopedstat <- dataAll %>%
  group_by(EthnicityGrouping) %>%
  summarise(Min = min(na.omit(as.numeric(EmbryosCreated))),
            Median = median(na.omit(as.numeric(EmbryosCreated))),
            Mean = mean(na.omit(as.numeric(EmbryosCreated))),
            SD = sd(na.omit(as.numeric(EmbryosCreated))),
            Max = max(na.omit(as.numeric(EmbryosCreated))),
            as_tibble_row(quantile(na.omit(as.numeric(EmbryosCreated)))),
            N = n()) %>%
  ungroup() %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = "Total", dataAll, 
                      Min = min(na.omit(as.numeric(EmbryosCreated))),
                      Median = median(na.omit(as.numeric(EmbryosCreated))),
                      Mean = mean(na.omit(as.numeric(EmbryosCreated))),
                      SD = sd(na.omit(as.numeric(EmbryosCreated))),
                      Max = max(na.omit(as.numeric(EmbryosCreated))),
                      as_tibble_row(quantile(na.omit(as.numeric(EmbryosCreated)))),
                      N = n()
  )
  )
  
EmbryosTransferredstat <- dataAll %>%
  group_by(EthnicityGrouping) %>%
  summarise(Min = min(na.omit(as.numeric(EmbryosTransferred))),
            Median = median(na.omit(as.numeric(EmbryosTransferred))),
            Mean = mean(na.omit(as.numeric(EmbryosTransferred))),
            SD = sd(na.omit(as.numeric(EmbryosTransferred))),
            Max = max(na.omit(as.numeric(EmbryosTransferred))),
            as_tibble_row(quantile(na.omit(as.numeric(EmbryosTransferred)))),
            N = n()) %>%
  ungroup() %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = "Total", dataAll, 
                      Min = min(na.omit(as.numeric(EmbryosTransferred))),
                      Median = median(na.omit(as.numeric(EmbryosTransferred))),
                      Mean = mean(na.omit(as.numeric(EmbryosTransferred))),
                      SD = sd(na.omit(as.numeric(EmbryosTransferred))),
                      Max = max(na.omit(as.numeric(EmbryosTransferred))),
                      as_tibble_row(quantile(na.omit(as.numeric(EmbryosTransferred)))),
                      N = n()
  )
  )

#### Stats for implantation rate ####
# implantationRateCIFilter <- function(data, ethnicity) {
#   dataSelect <- data %>%
#     filter(EthnicityGrouping == ethnicity)
# }

CIdata <- dataAll %>%
  filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & FundingSource != "Unknown")

t.test(na.omit(as.numeric(CIdata$ImplantationRate)), conf.level = 0.95)

sd(na.omit(as.numeric(CIdata$ImplantationRate)))

# unadjustedBlackCFdata <- implantationRateCIFilter(implantaionRateDF_unadjustedRAW, "Black")
# adjustedBlackCFdata <- implantationRateCIFilter(implantaionRateDF_adjustedRAW_pre2021, "Black")
# unadjustedBlackCF <- t.test(na.omit(as.numeric(unadjustedBlackCFdata$ImplantationRate)), conf.level = 0.95)
# adjustedBlackCF <- t.test(na.omit(as.numeric(adjustedBlackCFdata$ImplantationRate)), conf.level = 0.95)
# 
# unadjustedSACFdata <- implantationRateCIFilter(implantaionRateDF_unadjustedRAW, "South Asian")
# adjustedSACFdata <- implantationRateCIFilter(implantaionRateDF_adjustedRAW_pre2021, "South Asian")
# unadjustedSACF <- t.test(na.omit(as.numeric(unadjustedSACFdata$ImplantationRate)), conf.level = 0.95)
# adjustedSACF <- t.test(na.omit(as.numeric(adjustedSACFdata$ImplantationRate)), conf.level = 0.95)
# 
# unadjustedBlackCFdata <- implantationRateCIFilter(implantaionRateDF_unadjustedRAW, "Black")
# adjustedBlackCFdata <- implantationRateCIFilter(implantaionRateDF_adjustedRAW_pre2021, "Black")


#### Binomial confidence intervals #### 
confidenceFunction <- function(column) {
  RateSuccess <- sum(na.omit(as.numeric(column)) == 1)
  RateTotal <- sum(na.omit(as.numeric(column)) == 0) + sum(na.omit(as.numeric(column)) == 1)
  RateCI <- BinomCI(RateSuccess, RateTotal,
                     conf.level = 0.95,
                     method = "wilson")
}

liveBirthCI <- confidenceFunction(CIdata$LiveBirth)
miscarriageCI <- confidenceFunction(CIdata$Miscarriage)
multipleCI <- confidenceFunction(CIdata$MultiplePregnancy)
pregnancy <- confidenceFunction(CIdata$GestationalSacsDetected)
binomialNames <- c("Live Births", "Miscarriage","Multiple Pregnancy", "Pregnancy")

binomialCI <- data.frame(rbind(liveBirthCI, miscarriageCI, multipleCI, pregnancy))
binomialCI$binomialNames <- binomialNames

#### Write stats to descriptive excel file #### 
descriptiveStatisticList <- list("BMI" = BMIstat,
                                 "Age" = Agestat,
                                 "Eggs Collected" = EggColstat, 
                                 "Eggs Mixed IVF" = EggMixedstatIVF, 
                                 "Eggs Mixed ICSI" = EggMixedstatICSI, 
                                 "Embryos Developed" = EmbryosDevelopedstat, 
                                 "Embryos Transferred" = EmbryosTransferredstat
                                 #"Binomial confidence intervals" = binomialCI
                                 )

write.xlsx(descriptiveStatisticList, file = "Descriptive statistics.xlsx")

#### Eggs Mixed Divided by Eggs collected #### 
implantationRateStatData <- CIdata %>%
  filter(ICSIindicator == 1)

implantationRateStatEggsMixed <- sum(na.omit(as.numeric(implantationRateStatData$EggsMixed)))
implantationRateStatEggsCollected <- sum(na.omit(as.numeric(implantationRateStatData$EggsCollected)))
print(implantationRateStatEggsMixed / implantationRateStatEggsCollected)
