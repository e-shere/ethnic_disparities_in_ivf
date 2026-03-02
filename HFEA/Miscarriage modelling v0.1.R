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
if (!exists("miscarriageDF_unadjustedRAW") | !exists("miscarriageDF_adjustedRAW_post2021") |
    !exists("miscarriageDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  # miscarriageDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  miscarriageDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW
  
  miscarriageDF_unadjustedRAW <- miscarriageDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated"
           & as.numeric(EggsCollected) > 0)
  
  miscarriageDF_adjustedRAW_post2021 <- miscarriageDF_unadjustedRAW %>%
    filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
           & FundingSource != "Unknown"
    )
  
  miscarriageDF_adjustedRAW_pre2021 <- miscarriageDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
miscarriageDF_unadjusted <- miscarriageDF_unadjustedRAW %>%
  mutate(
    miscarriageDetected = factor(Miscarriage, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White")
  )

miscarriageDF_adjusted_post2021 <- miscarriageDF_adjustedRAW_post2021 %>%
  mutate(
    miscarriageDetected = factor(Miscarriage, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    patientBMINum = as.numeric(as.character(PatientBMI)),
    fundingSource = relevel(factor(FundingSource), ref = "Private"), 
    embryosTransferred = as.numeric(EmbryosTransferred),
    logEggsCollected = log(EggsCollected)
  )

miscarriageDF_adjusted_pre2021 <- miscarriageDF_adjustedRAW_pre2021 %>%
  mutate(
    miscarriageDetected = factor(Miscarriage, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private"),
    embryosTransferred = as.numeric(EmbryosTransferred),
    logEggsCollected = log(EggsCollected)
  )

#### Fit linear models ####
miscarriageDF_unadjustedModel <- glm(
  miscarriageDetected ~ ethnicityGroup,
  data = miscarriageDF_unadjusted,
  family = binomial(link = "logit")
)

miscarriageDF_adjustedModel_post2021 <- glm(
  miscarriageDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected + CycleYear,
  data = miscarriageDF_adjusted_post2021,
  family = binomial(link = "logit")
)

miscarriageDF_adjustedModel_pre2021 <- glm(
  miscarriageDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected + CycleYear,
  data = miscarriageDF_adjusted_pre2021,
  family = binomial(link = "logit")
)
# 
# miscarriageDF_adjustedModel_noBMI_ageAdjusted <- glm(
#   miscarriageDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:PatientAge,
#   data = miscarriageDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# miscarriageDF_adjustedModel_noBMI_fundingAdjusted <- glm(
#   miscarriageDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:fundingSource,
#   data = miscarriageDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# miscarriageDF_adjustedModel_BMI_BMIadjusted <- glm(
#   miscarriageDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected   + CycleYear +
#     ethnicityGroup:patientBMINum,
#   data = miscarriageDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )

# miscarriageDF_adjustedModel_noBMI_ageFundingAdjusted <- glm(
#   miscarriageDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:PatientAge +
#     ethnicityGroup:fundingSource,
#   data = miscarriageDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )

# miscarriageDF_adjustedModel_BMI_Alladjusted <- glm(
#   miscarriageDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected   + CycleYear +
#     ethnicityGroup:patientBMINum + ethnicityGroup:PatientAge + ethnicityGroup:fundingSource,
#   data = miscarriageDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )

#### View model summaries ####
summary(miscarriageDF_unadjustedModel)
summary(miscarriageDF_adjustedModel_post2021)
summary(miscarriageDF_adjustedModel_pre2021)
# summary(miscarriageDF_adjustedModel_noBMI_ageAdjusted)
# summary(miscarriageDF_adjustedModel_noBMI_fundingAdjusted)
# summary(miscarriageDF_adjustedModel_BMI_BMIadjusted)
# summary(miscarriageDF_adjustedModel_noBMI_ageFundingAdjusted)
# summary(miscarriageDF_adjustedModel_BMI_Alladjusted)