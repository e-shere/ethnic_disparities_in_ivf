library(readxl)
library(dplyr)
library(tidyverse)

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
if (!exists("gestationalSacDetectedDF_unadjustedRAW") | !exists("gestationalSacDetectedDF_adjustedRAW_post2021") |
    !exists("gestationalSacDetectedDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  # gestationalSacDetectedDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  gestationalSacDetectedDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW
  
  gestationalSacDetectedDF_unadjustedRAW <- gestationalSacDetectedDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated"
           & as.numeric(EggsCollected) > 0)
  
  gestationalSacDetectedDF_adjustedRAW_post2021 <- gestationalSacDetectedDF_unadjustedRAW %>%
    filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
           & FundingSource != "Unknown"
    )
  
  gestationalSacDetectedDF_adjustedRAW_pre2021 <- gestationalSacDetectedDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
gestationalSacDetectedDF_unadjusted <- gestationalSacDetectedDF_unadjustedRAW %>%
  mutate(
    gestationalSacDetectedDetected = factor(GestationalSacsDetected, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White")
  )

gestationalSacDetectedDF_adjusted_post2021 <- gestationalSacDetectedDF_adjustedRAW_post2021 %>%
  mutate(
    gestationalSacDetectedDetected = factor(GestationalSacsDetected, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    patientBMINum = as.numeric(as.character(PatientBMI)),
    fundingSource = relevel(factor(FundingSource), ref = "Private"), 
    embryosTransferred = as.numeric(EmbryosTransferred),
    logEggsCollected = log(EggsCollected)
  )

gestationalSacDetectedDF_adjusted_pre2021 <- gestationalSacDetectedDF_adjustedRAW_pre2021 %>%
  mutate(
    gestationalSacDetectedDetected = factor(GestationalSacsDetected, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private"),
    embryosTransferred = as.numeric(EmbryosTransferred),
    logEggsCollected = log(EggsCollected)
  )

#### Fit linear models ####
gestationalSacDetectedDF_unadjustedModel <- glm(
  gestationalSacDetectedDetected ~ ethnicityGroup,
  data = gestationalSacDetectedDF_unadjusted,
  family = binomial(link = "logit")
)

# gestationalSacDetectedDF_adjustedModel_post2021 <- glm(
#   gestationalSacDetectedDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + CycleYear,
#   data = gestationalSacDetectedDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )
# 
gestationalSacDetectedDF_adjustedModel_pre2021 <- glm(
  gestationalSacDetectedDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + CycleYear,
  data = gestationalSacDetectedDF_adjusted_pre2021,
  family = binomial(link = "logit")
)
# 
# gestationalSacDetectedDF_adjustedModel_noBMI_ageAdjusted <- glm(
#   gestationalSacDetectedDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:PatientAge,
#   data = gestationalSacDetectedDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# gestationalSacDetectedDF_adjustedModel_noBMI_fundingAdjusted <- glm(
#   gestationalSacDetectedDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:fundingSource,
#   data = gestationalSacDetectedDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# gestationalSacDetectedDF_adjustedModel_BMI_BMIadjusted <- glm(
#   gestationalSacDetectedDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected   + CycleYear +
#     ethnicityGroup:patientBMINum,
#   data = gestationalSacDetectedDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )

# gestationalSacDetectedDF_adjustedModel_noBMI_ageFundingAdjusted <- glm(
#   gestationalSacDetectedDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:PatientAge +
#     ethnicityGroup:fundingSource,
#   data = gestationalSacDetectedDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )

# gestationalSacDetectedDF_adjustedModel_BMI_Alladjusted <- glm(
#   gestationalSacDetectedDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected   + CycleYear +
#     ethnicityGroup:patientBMINum + ethnicityGroup:PatientAge + ethnicityGroup:fundingSource,
#   data = gestationalSacDetectedDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )

#### View model summaries ####
summary(gestationalSacDetectedDF_unadjustedModel)
# summary(gestationalSacDetectedDF_adjustedModel_post2021)
summary(gestationalSacDetectedDF_adjustedModel_pre2021)
# summary(gestationalSacDetectedDF_adjustedModel_noBMI_ageAdjusted)
# summary(gestationalSacDetectedDF_adjustedModel_noBMI_fundingAdjusted)
# summary(gestationalSacDetectedDF_adjustedModel_BMI_BMIadjusted)
# summary(gestationalSacDetectedDF_adjustedModel_noBMI_ageFundingAdjusted)
# summary(gestationalSacDetectedDF_adjustedModel_BMI_Alladjusted)