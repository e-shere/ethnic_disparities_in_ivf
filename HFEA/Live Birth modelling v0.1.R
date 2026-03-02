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
if (!exists("liveBirthDF_unadjustedRAW") | !exists("liveBirthDF_adjustedRAW_post2021") |
    !exists("liveBirthDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  #liveBirthDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  liveBirthDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW
  
  liveBirthDF_unadjustedRAW <- liveBirthDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated"
           & as.numeric(EggsCollected) > 0)
  
  liveBirthDF_adjustedRAW_post2021 <- liveBirthDF_unadjustedRAW %>%
    filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
           & FundingSource != "Unknown"
    )
  
  liveBirthDF_adjustedRAW_pre2021 <- liveBirthDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
liveBirthDF_unadjusted <- liveBirthDF_unadjustedRAW %>%
  mutate(
    liveBirth = factor(LiveBirth, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White")
  )

liveBirthDF_adjusted_post2021 <- liveBirthDF_adjustedRAW_post2021 %>%
  mutate(
    liveBirth = factor(LiveBirth, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    patientBMINum = as.numeric(as.character(PatientBMI)),
    fundingSource = relevel(factor(FundingSource), ref = "Private"), 
    embryosTransferred = as.numeric(EmbryosTransferred),
    logEggsCollected = log(EggsCollected)
  )

liveBirthDF_adjusted_pre2021 <- liveBirthDF_adjustedRAW_pre2021 %>%
  mutate(
    liveBirth = factor(LiveBirth, levels = c(0, 1), labels = c("Negative", "Positive")),
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private"),
    embryosTransferred = as.numeric(EmbryosTransferred),
    logEggsCollected = log(EggsCollected)
  )

#### Fit linear models ####
liveBirthDF_unadjustedModel <- glm(
  liveBirth ~ ethnicityGroup,
  data = liveBirthDF_unadjusted,
  family = binomial(link = "logit")
)

liveBirthDF_adjustedModel_post2021 <- glm(
  liveBirth ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected  + CycleYear,
  data = liveBirthDF_adjusted_post2021,
  family = binomial(link = "logit")
)

liveBirthDF_adjustedModel_pre2021 <- glm(
  liveBirth ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear,
  data = liveBirthDF_adjusted_pre2021,
  family = binomial(link = "logit")
)
# 
# liveBirthDF_adjustedModel_noBMI_ageAdjusted <- glm(
#   liveBirth ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:PatientAge,
#   data = liveBirthDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# liveBirthDF_adjustedModel_noBMI_fundingAdjusted <- glm(
#   liveBirth ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:fundingSource,
#   data = liveBirthDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# liveBirthDF_adjustedModel_BMI_BMIadjusted <- glm(
#   liveBirth ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected   + CycleYear +
#     ethnicityGroup:patientBMINum,
#   data = liveBirthDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )
# 
# liveBirthDF_adjustedModel_noBMI_ageFundingAdjusted <- glm(
#   liveBirth ~ ethnicityGroup + PatientAge + fundingSource + embryosTransferred + logEggsCollected   + CycleYear + ethnicityGroup:PatientAge +
#     ethnicityGroup:fundingSource,
#   data = liveBirthDF_adjusted_pre2021,
#   family = binomial(link = "logit")
# )
# 
# liveBirthDF_adjustedModel_BMI_Alladjusted <- glm(
#   liveBirth ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + embryosTransferred + logEggsCollected   + CycleYear +
#     ethnicityGroup:patientBMINum + ethnicityGroup:PatientAge + ethnicityGroup:fundingSource,
#   data = liveBirthDF_adjusted_post2021,
#   family = binomial(link = "logit")
# )


#### View model summaries ####
summary(liveBirthDF_unadjustedModel)
summary(liveBirthDF_adjustedModel_post2021)
# summary(liveBirthDF_adjustedModel_pre2021)
# summary(liveBirthDF_adjustedModel_noBMI_ageAdjusted)
# summary(liveBirthDF_adjustedModel_noBMI_fundingAdjusted)
# summary(liveBirthDF_adjustedModel_BMI_BMIadjusted)
# summary(liveBirthDF_adjustedModel_noBMI_ageFundingAdjusted)
# summary(liveBirthDF_adjustedModel_BMI_Alladjusted)