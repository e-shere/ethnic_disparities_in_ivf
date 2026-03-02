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
if (!exists("multiplePregnancyDF_unadjustedRAW") | !exists("multiplePregnancyDF_adjustedRAW_post2021") |
    !exists("multiplePregnancyDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  # multiplePregnancyDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  multiplePregnancyDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW
  
  multiplePregnancyDF_unadjustedRAW <- multiplePregnancyDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated"
           & as.numeric(EggsCollected) > 0)
  
  multiplePregnancyDF_adjustedRAW_post2021 <- multiplePregnancyDF_unadjustedRAW %>%
    filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
           & FundingSource != "Unknown"
    )
  
  multiplePregnancyDF_adjustedRAW_pre2021 <- multiplePregnancyDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
multiplePregnancyDF_unadjusted <- multiplePregnancyDF_unadjustedRAW %>%
  mutate(
    multiplePregnancyDetected = factor(MultiplePregnancy, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White")
  )

multiplePregnancyDF_adjusted_post2021 <- multiplePregnancyDF_adjustedRAW_post2021 %>%
  mutate(
    multiplePregnancyDetected = factor(MultiplePregnancy, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    patientBMINum = as.numeric(as.character(PatientBMI)),
    fundingSource = relevel(factor(FundingSource), ref = "Private"), 
    embryosTransferred = as.numeric(EmbryosTransferred),
    logEggsCollected = log(EggsCollected)
  )

multiplePregnancyDF_adjusted_pre2021 <- multiplePregnancyDF_adjustedRAW_pre2021 %>%
  mutate(
    multiplePregnancyDetected = factor(MultiplePregnancy, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private"),
    embryosTransferred = as.numeric(EmbryosTransferred),
    logEggsCollected = log(EggsCollected)
  )

#### Fit linear models ####
multiplePregnancyDF_unadjustedModel <- glm(
  multiplePregnancyDetected ~ ethnicityGroup,
  data = multiplePregnancyDF_unadjusted,
  family = binomial(link = "logit")
)

multiplePregnancyDF_adjustedModel_post2021 <- glm(
  multiplePregnancyDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected + CycleYear,
  data = multiplePregnancyDF_adjusted_post2021,
  family = binomial(link = "logit")
)

multiplePregnancyDF_adjustedModel_pre2021 <- glm(
  multiplePregnancyDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected + CycleYear,
  data = multiplePregnancyDF_adjusted_pre2021,
  family = binomial(link = "logit")
)

# multiplePregnancyDF_adjustedModel_noBMI_ageAdjusted <- glm(
#   multiplePregnancyDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:PatientAge,
#   data = multiplePregnancyDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# multiplePregnancyDF_adjustedModel_noBMI_fundingAdjusted <- glm(
#   multiplePregnancyDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:fundingSource,
#   data = multiplePregnancyDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# multiplePregnancyDF_adjustedModel_BMI_BMIadjusted <- glm(
#   multiplePregnancyDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected   + CycleYear +
#     ethnicityGroup:patientBMINum,
#   data = multiplePregnancyDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )
# 
# multiplePregnancyDF_adjustedModel_noBMI_ageFundingAdjusted <- glm(
#   multiplePregnancyDetected ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:PatientAge +
#     ethnicityGroup:fundingSource,
#   data = multiplePregnancyDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# multiplePregnancyDF_adjustedModel_BMI_Alladjusted <- glm(
#   multiplePregnancyDetected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected   + CycleYear +
#     ethnicityGroup:patientBMINum + ethnicityGroup:PatientAge + ethnicityGroup:fundingSource,
#   data = multiplePregnancyDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )

#### View model summaries ####
summary(multiplePregnancyDF_unadjustedModel)
summary(multiplePregnancyDF_adjustedModel_post2021)
summary(multiplePregnancyDF_adjustedModel_pre2021)
# summary(multiplePregnancyDF_adjustedModel_noBMI_ageAdjusted)
# summary(multiplePregnancyDF_adjustedModel_noBMI_fundingAdjusted)
# summary(multiplePregnancyDF_adjustedModel_BMI_BMIadjusted)
# summary(multiplePregnancyDF_adjustedModel_noBMI_ageFundingAdjusted)
# summary(multiplePregnancyDF_adjustedModel_BMI_Alladjusted)