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
if (!exists("fertilisationRateDF_unadjustedRAW") | !exists("fertilisationRateDF_adjustedRAW_post2021") |
    !exists("fertilisationRateDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  # fertilisationRateDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  fertilisationRateDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW %>%
    filter(ICSIindicator == 1)
  
  fertilisationRateDF_unadjustedRAW <- fertilisationRateDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & as.numeric(FertilisationRate) <= 1
           & EthnicityGrouping != "Not Stated" & as.numeric(EggsCollected) > 0)
  
  # fertilisationRateDF_adjustedRAW_post2021 <- fertilisationRateDF_unadjustedRAW %>%
  #   filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
  #          & FundingSource != "Unknown"
  #   )
  
  fertilisationRateDF_adjustedRAW_pre2021 <- fertilisationRateDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
fertilisationRateDF_unadjusted <- fertilisationRateDF_unadjustedRAW %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White")
  )

# fertilisationRateDF_adjusted_post2021 <- fertilisationRateDF_adjustedRAW_post2021 %>%
#   mutate(
#     ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
#     patientBMINum = as.numeric(as.character(PatientBMI)),
#     fundingSource = relevel(factor(FundingSource), ref = "Private")                           
#   )

fertilisationRateDF_adjusted_pre2021 <- fertilisationRateDF_adjustedRAW_pre2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private") 
  )

#### Fit linear models ####
fertilisationRateMixingDF_unadjustedModel <- lm(
  as.numeric(FertilisationRateMixing) ~ ethnicityGroup,
  data = fertilisationRateDF_unadjusted
)

# fertilisationRateMixingDF_adjustedModel_post2021 <- lm(
#   FertilisationRateMixing ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear,
#   data = fertilisationRateDF_adjusted_post2021
# )

fertilisationRateMixingDF_adjustedModel_pre2021 <- lm(
  as.numeric(FertilisationRateMixing) ~ ethnicityGroup + PatientAge + fundingSource + CycleYear,
  data = fertilisationRateDF_adjusted_pre2021
)

# fertilisationRateMixingDF_adjustedModel_noBMI_ageAdjusted <- lm(
#   FertilisationRate ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:PatientAge,
#   data = fertilisationRateDF_adjusted_pre2021
# )
# 
# fertilisationRateMixingDF_adjustedModel_noBMI_fundingAdjusted <- lm(
#   FertilisationRate ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:fundingSource,
#   data = fertilisationRateDF_adjusted_pre2021
# )
# 
# fertilisationRateMixingDF_adjustedModel_BMI_BMIAdjusted <- lm(
#   FertilisationRate ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear + 
#     ethnicityGroup:patientBMINum,
#   data = fertilisationRateDF_adjusted_post2021
# )
# 
# fertilisationRateMixingDF_adjustedModel_noBMI_ageFundingAdjusted <- lm(
#   FertilisationRate ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:fundingSource +
#     ethnicityGroup:PatientAge,
#   data = fertilisationRateDF_adjusted_pre2021
# )
# 
# fertilisationRateMixingDF_adjustedModel_BMI_allAdjusted <- lm(
#   FertilisationRate ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear + 
#     ethnicityGroup:patientBMINum + ethnicityGroup:PatientAge + ethnicityGroup:fundingSource,
#   data = fertilisationRateDF_adjusted_post2021
# )

#### View model summaries ####
summary(fertilisationRateMixingDF_unadjustedModel)
# summary(fertilisationRateMixingDF_adjustedModel_post2021)
summary(fertilisationRateMixingDF_adjustedModel_pre2021)
# summary(fertilisationRateMixingDF_adjustedModel_noBMI_ageAdjusted)
# summary(fertilisationRateMixingDF_adjustedModel_noBMI_fundingAdjusted)
# summary(fertilisationRateMixingDF_adjustedModel_BMI_BMIAdjusted)
# summary(fertilisationRateMixingDF_adjustedModel_noBMI_ageFundingAdjusted)
# summary(fertilisationRateMixingDF_adjustedModel_BMI_allAdjusted)