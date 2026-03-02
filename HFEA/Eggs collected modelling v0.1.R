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
if (!exists("eggCollectionDF_unadjustedRAW") | !exists("eggCollectionDF_adjustedRAW_post2021") |
    !exists("eggCollectionDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  eggCollectionDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  
  eggCollectionDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated")
  
  eggCollectionDF_adjustedRAW_post2021 <- eggCollectionDF_unadjustedRAW %>%
    filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
           & FundingSource != "Unknown"
    )
  
  eggCollectionDF_adjustedRAW_pre2021 <- eggCollectionDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
eggCollectionDF_unadjusted <- eggCollectionDF_unadjustedRAW %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White")
  )

eggCollectionDF_adjusted_post2021 <- eggCollectionDF_adjustedRAW_post2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    patientBMINum = as.numeric(as.character(PatientBMI)),
    fundingSource = relevel(factor(FundingSource), ref = "Private")                           
  )

eggCollectionDF_adjusted_pre2021 <- eggCollectionDF_adjustedRAW_pre2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private") 
  )

#### Fit linear models ####
eggCollectionDF_unadjustedModel <- glm(
  EggsCollected ~ ethnicityGroup,
  data = eggCollectionDF_unadjusted,
  family = poisson(link = "log")
)

# eggCollectionDF_adjustedModel_post2021 <- glm(
#   EggsCollected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear,
#   data = eggCollectionDF_adjusted_post2021,
#   family = poisson(link = "log")
# )

eggCollectionDF_adjustedModel_pre2021 <- glm(
  EggsCollected ~ ethnicityGroup + PatientAge + fundingSource + CycleYear,
  data = eggCollectionDF_adjusted_pre2021,
  family = poisson(link = "log")
)

# eggCollectionDF_adjustedModel_noBMI_ageAdjusted <- glm(
#   EggsCollected ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:PatientAge,
#   data = eggCollectionDF_adjusted_pre2021,
#   family = poisson(link = "log")
# )
# 
# eggCollectionDF_adjustedModel_noBMI_fundingAdjusted <- glm(
#   EggsCollected ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:fundingSource,
#   data = eggCollectionDF_adjusted_pre2021,
#   family = poisson(link = "log")
# )
# 
# eggCollectionDF_adjustedModel_BMI_BMIAdjusted <- glm(
#   EggsCollected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear + 
#                   ethnicityGroup:patientBMINum,
#   data = eggCollectionDF_adjusted_post2021,
#   family = poisson(link = "log")
# )
# 
# eggCollectionDF_adjustedModel_noBMI_ageFundingAdjusted <- glm(
#   EggsCollected ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:fundingSource +
#                   ethnicityGroup:PatientAge,
#   data = eggCollectionDF_adjusted_pre2021,
#   family = poisson(link = "log")
# )
# 
# eggCollectionDF_adjustedModel_BMI_allAdjusted <- glm(
#   EggsCollected ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear + 
#                   ethnicityGroup:patientBMINum + ethnicityGroup:fundingSource + ethnicityGroup:PatientAge,
#   data = eggCollectionDF_adjusted_post2021,
#   family = poisson(link = "log")
# )

#### View model summaries ####
summary(eggCollectionDF_unadjustedModel)
# summary(eggCollectionDF_adjustedModel_post2021)
summary(eggCollectionDF_adjustedModel_pre2021)
# summary(eggCollectionDF_adjustedModel_noBMI_ageAdjusted)
# summary(eggCollectionDF_adjustedModel_noBMI_fundingAdjusted)
# summary(eggCollectionDF_adjustedModel_BMI_BMIAdjusted)
# summary(eggCollectionDF_adjustedModel_noBMI_ageFundingAdjusted)
# summary(eggCollectionDF_adjustedModel_BMI_allAdjusted)

#### Get cycle counts just in case ####
eggCollectionDF_adjusted_post2021 %>% count(ethnicityGroup, fundingSource)
eggCollectionDF_adjusted_pre2021 %>% count(ethnicityGroup, fundingSource)