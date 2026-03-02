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
if (!exists("embryosCreatedDF_unadjustedRAW") | !exists("embryosCreatedDF_adjustedRAW_post2021") |
    !exists("embryosCreatedDF_adjustedRAW_pre2021")) {
  # Read table into data frame
  # embryosCreatedDF_unadjustedRAW <- dataLoad("Model data v0.2.xlsx", "Model data")
  
  embryosCreatedDF_unadjustedRAW <- eggCollectionDF_unadjustedRAW
  
  embryosCreatedDF_unadjustedRAW <- embryosCreatedDF_unadjustedRAW %>%
    filter(EthnicityGrouping != "Mixed" & EthnicityGrouping != "Other" & EthnicityGrouping != "Not Stated"
           & as.numeric(EggsCollected) > 0)
  
  embryosCreatedDF_adjustedRAW_post2021 <- embryosCreatedDF_unadjustedRAW %>%
    filter(CycleYear >= 2021 & PatientBMI != "NULL" & as.numeric(PatientBMI) >= 18 & as.numeric(PatientBMI) <= 50 
           & FundingSource != "Unknown"
    )
  
  embryosCreatedDF_adjustedRAW_pre2021 <- embryosCreatedDF_unadjustedRAW %>%
    filter(FundingSource != "Unknown")
}

#### Format data for modelling ####
embryosCreatedDF_unadjusted <- embryosCreatedDF_unadjustedRAW %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    EmbryosCreated = as.numeric(EmbryosCreated)
  )

embryosCreatedDF_adjusted_post2021 <- embryosCreatedDF_adjustedRAW_post2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    patientBMINum = as.numeric(as.character(PatientBMI)),
    fundingSource = relevel(factor(FundingSource), ref = "Private"),
    EmbryosCreated = as.numeric(EmbryosCreated)                        
  )

embryosCreatedDF_adjusted_pre2021 <- embryosCreatedDF_adjustedRAW_pre2021 %>%
  mutate(
    ethnicityGroup = relevel(factor(EthnicityGrouping), ref = "White"),
    fundingSource = relevel(factor(FundingSource), ref = "Private"),
    EmbryosCreated = as.numeric(EmbryosCreated) 
  )

#### Fit linear models ####
embryosCreatedDF_unadjustedModel <- glm(
  EmbryosCreated ~ ethnicityGroup,
  data = embryosCreatedDF_unadjusted,
  family = poisson(link = "log")
)

embryosCreatedDF_adjustedModel_post2021 <- glm(
  EmbryosCreated ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear,
  data = embryosCreatedDF_adjusted_post2021,
  family = poisson(link = "log")
)

embryosCreatedDF_adjustedModel_pre2021 <- glm(
  EmbryosCreated ~ ethnicityGroup + PatientAge + fundingSource + CycleYear,
  data = embryosCreatedDF_adjusted_pre2021,
  family = poisson(link = "log")
)

embryosCreatedDF_adjustedModel_noBMI_ageAdjusted <- glm(
  EmbryosCreated ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:PatientAge,
  data = embryosCreatedDF_adjusted_pre2021,
  family = poisson(link = "log")
)

embryosCreatedDF_adjustedModel_noBMI_fundingAdjusted <- glm(
  EmbryosCreated ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:fundingSource,
  data = embryosCreatedDF_adjusted_pre2021,
  family = poisson(link = "log")
)

embryosCreatedDF_adjustedModel_BMI_BMIAdjusted <- glm(
  EmbryosCreated ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear + 
    ethnicityGroup:patientBMINum,
  data = embryosCreatedDF_adjusted_post2021,
  family = poisson(link = "log")
)

embryosCreatedDF_adjustedModel_noBMI_ageFundingAdjusted <- glm(
  EmbryosCreated ~ ethnicityGroup + PatientAge + fundingSource + CycleYear + ethnicityGroup:fundingSource +
    ethnicityGroup:PatientAge,
  data = embryosCreatedDF_adjusted_pre2021,
  family = poisson(link = "log")
)

embryosCreatedDF_adjustedModel_BMI_allAdjusted <- glm(
  EmbryosCreated ~ ethnicityGroup + PatientAge + patientBMINum + fundingSource + CycleYear + 
    ethnicityGroup:patientBMINum + ethnicityGroup:fundingSource + ethnicityGroup:PatientAge,
  data = embryosCreatedDF_adjusted_post2021,
  family = poisson(link = "log")
)

#### View model summaries ####
summary(embryosCreatedDF_unadjustedModel)
summary(embryosCreatedDF_adjustedModel_post2021)
summary(embryosCreatedDF_adjustedModel_pre2021)
summary(embryosCreatedDF_adjustedModel_noBMI_ageAdjusted)
summary(embryosCreatedDF_adjustedModel_noBMI_fundingAdjusted)
summary(embryosCreatedDF_adjustedModel_BMI_BMIAdjusted)
summary(embryosCreatedDF_adjustedModel_noBMI_ageFundingAdjusted)
summary(embryosCreatedDF_adjustedModel_BMI_allAdjusted)