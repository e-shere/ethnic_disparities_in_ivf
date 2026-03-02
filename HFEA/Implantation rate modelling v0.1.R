library(readxl)
library(dplyr)
library(tidyverse)
library(MASS)

# Set working directory
wd <- r"(redacted)"
setwd(wd)

#### Create data load and format function ####
dataLoad <- function(fileName, sheetName) {
  allData <- read_xlsx(path = fileName, sheet = sheetName)
  allDataFrame <- data.frame(allData)
  names(allDataFrame) <- gsub("\\.", "", names(allDataFrame))
  return(allDataFrame)
}

#### Load data into data frame ####
if (!exists("implantaionRateDF_unadjustedRAW") | !exists("implantaionRateDF_adjustedRAW_post2021") |
    !exists("implantaionRateDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  # implantaionRateDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  implantaionRateDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW %>% filter(
    eggCollectionDF_unadjustedRAW$ImplantationRate != "NULL")
  implantaionRateDF_unadjustedRAW$ImpRateCategory <- "NULL"
  implantaionRateDF_unadjustedRAW$ImpRateCategory[implantaionRateDF_unadjustedRAW$ImplantationRate == 0] <- "No implant"
  implantaionRateDF_unadjustedRAW$ImpRateCategory[implantaionRateDF_unadjustedRAW$ImplantationRate > 0 & 
                                                    implantaionRateDF_unadjustedRAW$ImplantationRate < 1] <- "Partial implant"
  implantaionRateDF_unadjustedRAW$ImpRateCategory[implantaionRateDF_unadjustedRAW$ImplantationRate >= 1] <- "Full implant"
  
  implantaionRateDF_unadjustedRAW <- implantaionRateDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated"
           & as.numeric(EggsCollected) > 0)
  
  implantaionRateDF_adjustedRAW_post2021 <- implantaionRateDF_unadjustedRAW %>%
    filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
           & FundingSource != "Unknown"
    )
  
  implantaionRateDF_adjustedRAW_pre2021 <- implantaionRateDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
implantaionRateDF_unadjusted <- implantaionRateDF_unadjustedRAW %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    implantationRate = factor(ImpRateCategory, 
                                      levels = c("No implant", "Partial implant", "Full implant"),
                                      ordered = TRUE)
  )

implantaionRateDF_adjusted_post2021 <- implantaionRateDF_adjustedRAW_post2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    patientBMINum = as.numeric(as.character(PatientBMI)),
    fundingSource = relevel(factor(FundingSource), ref = "Private"), 
    embryosTransferred = as.numeric(EmbryosTransferred),
    implantationRate = factor(ImpRateCategory, 
                              levels = c("No implant", "Partial implant", "Full implant"),
                              ordered = TRUE),
    cycleYearAdjusted = CycleYear - 2007,
    logEggsCollected = log(EggsCollected)
  )

implantaionRateDF_adjusted_pre2021 <- implantaionRateDF_adjustedRAW_pre2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private"),
    embryosTransferred = as.numeric(EmbryosTransferred),
    implantationRate = factor(ImpRateCategory, 
                              levels = c("No implant", "Partial implant", "Full implant"),
                              ordered = TRUE),
    cycleYearAdjusted = CycleYear - 2007,
    logEggsCollected = log(EggsCollected)
  )

#### Fit linear models ####
implantaionRateDF_unadjustedModel <- polr(
  implantationRate ~ ethnicityGroup,
  data = implantaionRateDF_unadjusted,
  Hess=TRUE
)

implantaionRateDF_adjustedModel_post2021 <- polr(
  implantationRate ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected + cycleYearAdjusted,
  data = implantaionRateDF_adjusted_post2021,
  Hess=TRUE
)

implantaionRateDF_adjustedModel_pre2021 <- polr(
  implantationRate ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected + cycleYearAdjusted,
  data = implantaionRateDF_adjusted_pre2021,
  Hess=TRUE
)
# 
# implantaionRateDF_adjustedModel_noBMI_ageAdjusted <- polr(
#   implantationRate ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + cycleYearAdjusted +
#     ethnicityGroup:PatientAge,
#   data = implantaionRateDF_adjusted_pre2021,
#   Hess=TRUE
# )
# 
# implantaionRateDF_adjustedModel_noBMI_fundingAdjusted <- polr(
#   implantationRate ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + cycleYearAdjusted +
#     ethnicityGroup:fundingSource,
#   data = implantaionRateDF_adjusted_pre2021,
#   Hess=TRUE
# )
# 
# implantaionRateDF_adjustedModel_BMI_BMIAdjusted <- polr(
#   implantationRate ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + cycleYearAdjusted +
#     ethnicityGroup:patientBMINum,
#   data = implantaionRateDF_adjusted_post2021,
#   Hess=TRUE
# )
# 
# implantaionRateDF_adjustedModel_noBMI_ageFundingAdjusted <- polr(
#   implantationRate ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + cycleYearAdjusted +
#     ethnicityGroup:PatientAge + ethnicityGroup:fundingSource,
#   data = implantaionRateDF_adjusted_pre2021,
#   Hess=TRUE
# )

# implantaionRateDF_adjustedModel_BMI_AllAdjusted <- polr(
#   implantationRate ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + cycleYearAdjusted +
#     ethnicityGroup:patientBMINum + ethnicityGroup:PatientAge + ethnicityGroup:fundingSource,
#   data = implantaionRateDF_adjusted_post2021,
#   Hess=TRUE
# )

#### View model summaries ####
summary(implantaionRateDF_unadjustedModel)
summary(implantaionRateDF_adjustedModel_post2021)
summary(implantaionRateDF_adjustedModel_pre2021)
# summary(implantaionRateDF_adjustedModel_noBMI_ageAdjusted)
# summary(implantaionRateDF_adjustedModel_noBMI_fundingAdjusted)
# summary(implantaionRateDF_adjustedModel_BMI_BMIAdjusted)
# summary(implantaionRateDF_adjustedModel_noBMI_ageFundingAdjusted)
# summary(implantaionRateDF_adjustedModel_BMI_AllAdjusted)