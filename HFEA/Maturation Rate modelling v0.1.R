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
if (!exists("maturationRateDF_unadjustedRAW") | !exists("maturationRateDF_adjustedRAW_post2021") |
    !exists("maturationRateDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  # maturationRateDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  maturationRateDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW %>%
    filter(ICSIindicator == 1)
  
  maturationRateDF_unadjustedRAW <- maturationRateDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated"
           & as.numeric(EggsCollected) > 0)
  
  maturationRateDF_adjustedRAW_post2021 <- maturationRateDF_unadjustedRAW %>%
    filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
           & FundingSource != "Unknown"
    )
  
  maturationRateDF_adjustedRAW_pre2021 <- maturationRateDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
maturationRateDF_unadjusted <- maturationRateDF_unadjustedRAW %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White")
  )

maturationRateDF_adjusted_post2021 <- maturationRateDF_adjustedRAW_post2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    patientBMINum = as.numeric(as.character(PatientBMI)),
    fundingSource = relevel(factor(FundingSource), ref = "Private")                           
  )

maturationRateDF_adjusted_pre2021 <- maturationRateDF_adjustedRAW_pre2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private") 
  )

#### Fit linear models ####
maturationRateDF_unadjustedModel <- lm(
  MaturationRate ~ ethnicityGroup,
  data = maturationRateDF_unadjusted
)

maturationRateDF_adjustedModel_post2021 <- lm(
  MaturationRate ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear,
  data = maturationRateDF_adjusted_post2021
)

maturationRateDF_adjustedModel_pre2021 <- lm(
  MaturationRate ~ ethnicityGroup + PatientAge + fundingSource + CycleYear,
  data = maturationRateDF_adjusted_pre2021
)

# maturationRateDF_adjustedModel_noBMI_ageAdjusted <- lm(
#   MaturationRate ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:PatientAge,
#   data = maturationRateDF_adjusted_pre2021
# )
# 
# maturationRateDF_adjustedModel_noBMI_fundingAdjusted <- lm(
#   MaturationRate ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:fundingSource,
#   data = maturationRateDF_adjusted_pre2021
# )
# 
# maturationRateDF_adjustedModel_BMI_BMIAdjusted <- lm(
#   MaturationRate ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear + 
#     ethnicityGroup:patientBMINum,
#   data = maturationRateDF_adjusted_post2021
# )
# 
# maturationRateDF_adjustedModel_noBMI_ageFundingAdjusted <- lm(
#   MaturationRate ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:fundingSource +
#     ethnicityGroup:PatientAge,
#   data = maturationRateDF_adjusted_pre2021
# )
# 
# maturationRateDF_adjustedModel_BMI_allAdjusted <- lm(
#   MaturationRate ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear + 
#     ethnicityGroup:patientBMINum + ethnicityGroup:PatientAge + ethnicityGroup:fundingSource,
#   data = maturationRateDF_adjusted_post2021
# )

#### View model summaries ####
summary(maturationRateDF_unadjustedModel)
summary(maturationRateDF_adjustedModel_post2021)
summary(maturationRateDF_adjustedModel_pre2021)
# summary(maturationRateDF_adjustedModel_noBMI_ageAdjusted)
# summary(maturationRateDF_adjustedModel_noBMI_fundingAdjusted)
# summary(maturationRateDF_adjustedModel_BMI_BMIAdjusted)
# summary(maturationRateDF_adjustedModel_noBMI_ageFundingAdjusted)
# summary(maturationRateDF_adjustedModel_BMI_allAdjusted)