library(Hmisc)
library(openxlsx)
library(readxl)
library(dplyr)
library(tidyverse)

# Set working directory
wd <- r"(redacted)"
setwd(wd)

dataAll <- dataLoad("Model data v0.2.xlsx", "Model data")

# Set working directory
wd <- r"(redacted)"
setwd(wd)

#### Get N numbers for implantation rate####
ImplantationRateN <- dataAll %>%
  filter(as.numeric(ImplantationRate) >= 0) %>%
  group_by(EthnicityGrouping) %>%
  summarise(N = sum(is.na(ImplantationRate) == FALSE),
            Missing = 0,
            Mean = mean(na.omit(as.numeric(ImplantationRate))),
            SD = sd(na.omit(as.numeric(ImplantationRate))),
            CILower = mean(na.omit(as.numeric(ImplantationRate))) -
              qt(0.975, 
               df = (sum(is.na(ImplantationRate) == FALSE) - 1)
               ) *
              (sd(na.omit(as.numeric(ImplantationRate))) / 
                 sqrt(sum(is.na(ImplantationRate) == FALSE)))
              ,
            CIUpper = mean(na.omit(as.numeric(ImplantationRate))) +
              qt(0.975, 
                 df = (sum(is.na(ImplantationRate) == FALSE) - 1)
              ) *
              (sd(na.omit(as.numeric(ImplantationRate))) / 
                 sqrt(sum(is.na(ImplantationRate) == FALSE)))
  ) %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = 'Total', filter(dataAll, as.numeric(ImplantationRate) >= 0),
                      N = sum(is.na(ImplantationRate) == FALSE),
                      Missing = 0,
                      Mean = mean(na.omit(as.numeric(ImplantationRate))),
                      SD = sd(na.omit(as.numeric(ImplantationRate))),
                      CILower = mean(na.omit(as.numeric(ImplantationRate))) -
                        qt(0.975, 
                           df = (sum(is.na(ImplantationRate) == FALSE) - 1)
                        ) *
                        (sd(na.omit(as.numeric(ImplantationRate))) / 
                           sqrt(sum(is.na(ImplantationRate) == FALSE)))
                      ,
                      CIUpper = mean(na.omit(as.numeric(ImplantationRate))) +
                        qt(0.975, 
                           df = (sum(is.na(ImplantationRate) == FALSE) - 1)
                        ) *
                        (sd(na.omit(as.numeric(ImplantationRate))) / 
                           sqrt(sum(is.na(ImplantationRate) == FALSE)))
                )
  )

#### Get N numbers for miscarriage rate####
MiscarriageN <- dataAll %>%
  filter(Miscarriage >= 0) %>%
  group_by(EthnicityGrouping) %>%
  summarise(N = sum(is.na(Miscarriage) == FALSE),
            Missing = 0,
            NMiscarriage = sum(na.omit(as.numeric(Miscarriage)) == 1),
            Percentage = sum(na.omit(as.numeric(Miscarriage)) == 1) / sum(is.na(Miscarriage) == FALSE),
            SD = sd(na.omit(as.numeric(Miscarriage))),
            CILower = binconf(x = sum(na.omit(as.numeric(Miscarriage)) == 1),
                         n = sum(is.na(Miscarriage) == FALSE), 
                         alpha = .05
                         )[ ,2],
            CIUpper = binconf(x = sum(na.omit(as.numeric(Miscarriage)) == 1),
                              n = sum(is.na(Miscarriage) == FALSE), 
                              alpha = .05
                        )[ ,3]
  ) %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = 'Total', filter(dataAll, Miscarriage >= 0),
                      N = sum(is.na(Miscarriage) == FALSE),
                      Missing = 0,
                      NMiscarriage = sum(na.omit(as.numeric(Miscarriage)) == 1),
                      Percentage = sum(na.omit(as.numeric(Miscarriage)) == 1) / sum(is.na(Miscarriage) == FALSE),
                      SD = sd(na.omit(as.numeric(Miscarriage))),
                      CILower = binconf(x = sum(na.omit(as.numeric(Miscarriage)) == 1),
                                        n = sum(is.na(Miscarriage) == FALSE), 
                                        alpha = .05
                      )[ ,2],
                      CIUpper = binconf(x = sum(na.omit(as.numeric(Miscarriage)) == 1),
                                        n = sum(is.na(Miscarriage) == FALSE), 
                                        alpha = .05
                      )[ ,3]
                )
  )

#### Get N numbers for clinical pregnancy rate####
ClinicalPregnancyN <- dataAll %>%
  filter(GestationalSacsDetected >= 0) %>%
  group_by(EthnicityGrouping) %>%
  summarise(N = sum(is.na(GestationalSacsDetected) == FALSE),
            Missing = 0,
            NClinicalPreg = sum(na.omit(as.numeric(GestationalSacsDetected)) == 1),
            Percentage = sum(na.omit(as.numeric(GestationalSacsDetected)) == 1) / 
              sum(is.na(GestationalSacsDetected) == FALSE),
            SD = sd(na.omit(as.numeric(GestationalSacsDetected))),
            CILower = binconf(x = sum(na.omit(as.numeric(GestationalSacsDetected)) == 1),
                              n = sum(is.na(GestationalSacsDetected) == FALSE), 
                              alpha = .05
            )[ ,2],
            CIUpper = binconf(x = sum(na.omit(as.numeric(GestationalSacsDetected)) == 1),
                              n = sum(is.na(GestationalSacsDetected) == FALSE), 
                              alpha = .05
            )[ ,3]
  ) %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = 'Total', filter(dataAll, GestationalSacsDetected >= 0),
                      N = sum(is.na(GestationalSacsDetected) == FALSE),
                      Missing = 0,
                      NClinicalPreg = sum(na.omit(as.numeric(GestationalSacsDetected)) == 1),
                      Percentage = sum(na.omit(as.numeric(GestationalSacsDetected)) == 1) / 
                        sum(is.na(GestationalSacsDetected) == FALSE),
                      SD = sd(na.omit(as.numeric(GestationalSacsDetected))),
                      CILower = binconf(x = sum(na.omit(as.numeric(GestationalSacsDetected)) == 1),
                                        n = sum(is.na(GestationalSacsDetected) == FALSE), 
                                        alpha = .05
                      )[ ,2],
                      CIUpper = binconf(x = sum(na.omit(as.numeric(GestationalSacsDetected)) == 1),
                                        n = sum(is.na(GestationalSacsDetected) == FALSE), 
                                        alpha = .05
                      )[ ,3]
  )
  )

#### Get N numbers for multiple pregnancy rate####
MultiplePregnancyN <- dataAll %>%
  filter(MultiplePregnancy >= 0) %>%
  group_by(EthnicityGrouping) %>%
  summarise(N = sum(is.na(MultiplePregnancy) == FALSE),
            Missing = 0,
            NMultiplePreg = sum(na.omit(as.numeric(MultiplePregnancy)) == 1),
            Percentage = sum(na.omit(as.numeric(MultiplePregnancy)) == 1) / 
              sum(is.na(MultiplePregnancy) == FALSE),
            SD = sd(na.omit(as.numeric(MultiplePregnancy))),
            CILower = binconf(x = sum(na.omit(as.numeric(MultiplePregnancy)) == 1),
                              n = sum(is.na(MultiplePregnancy) == FALSE), 
                              alpha = .05
            )[ ,2],
            CIUpper = binconf(x = sum(na.omit(as.numeric(MultiplePregnancy)) == 1),
                              n = sum(is.na(MultiplePregnancy) == FALSE), 
                              alpha = .05
            )[ ,3]
  ) %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = 'Total', filter(dataAll, MultiplePregnancy >= 0),
                      N = sum(is.na(MultiplePregnancy) == FALSE),
                      Missing = 0,
                      NMultiplePreg = sum(na.omit(as.numeric(MultiplePregnancy)) == 1),
                      Percentage = sum(na.omit(as.numeric(MultiplePregnancy)) == 1) / 
                        sum(is.na(MultiplePregnancy) == FALSE),
                      SD = sd(na.omit(as.numeric(MultiplePregnancy))),
                      CILower = binconf(x = sum(na.omit(as.numeric(MultiplePregnancy)) == 1),
                                        n = sum(is.na(MultiplePregnancy) == FALSE), 
                                        alpha = .05
                      )[ ,2],
                      CIUpper = binconf(x = sum(na.omit(as.numeric(MultiplePregnancy)) == 1),
                                        n = sum(is.na(MultiplePregnancy) == FALSE), 
                                        alpha = .05
                      )[ ,3]
  )
  )

#### Get N numbers for live birth rate####
LiveBirthN <- dataAll %>%
  filter(LiveBirth >= 0) %>%
  group_by(EthnicityGrouping) %>%
  summarise(N = sum(is.na(LiveBirth) == FALSE),
            Missing = 0,
            NLiveBirth = sum(na.omit(as.numeric(LiveBirth)) == 1),
            Percentage = sum(na.omit(as.numeric(LiveBirth)) == 1) / 
              sum(is.na(LiveBirth) == FALSE),
            SD = sd(na.omit(as.numeric(LiveBirth))),
            CILower = binconf(x = sum(na.omit(as.numeric(LiveBirth)) == 1),
                              n = sum(is.na(LiveBirth) == FALSE), 
                              alpha = .05
            )[ ,2],
            CIUpper = binconf(x = sum(na.omit(as.numeric(LiveBirth)) == 1),
                              n = sum(is.na(LiveBirth) == FALSE), 
                              alpha = .05
            )[ ,3]
  ) %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = 'Total', filter(dataAll, LiveBirth >= 0),
                      N = sum(is.na(LiveBirth) == FALSE),
                      Missing = 0,
                      NLiveBirth = sum(na.omit(as.numeric(LiveBirth)) == 1),
                      Percentage = sum(na.omit(as.numeric(LiveBirth)) == 1) / 
                        sum(is.na(LiveBirth) == FALSE),
                      SD = sd(na.omit(as.numeric(LiveBirth))),
                      CILower = binconf(x = sum(na.omit(as.numeric(LiveBirth)) == 1),
                                        n = sum(is.na(LiveBirth) == FALSE), 
                                        alpha = .05
                      )[ ,2],
                      CIUpper = binconf(x = sum(na.omit(as.numeric(LiveBirth)) == 1),
                                        n = sum(is.na(LiveBirth) == FALSE), 
                                        alpha = .05
                      )[ ,3]
  )
  )

#### Get N numbers for maturation birth rate####
MaturationRateN <- dataAll %>%
  filter(MaturationRate >= 0 & ICSIindicator == 1) %>%
  group_by(EthnicityGrouping) %>%
  summarise(N = sum(is.na(MaturationRate) == FALSE),
            Missing = 0,
            Mean = mean(na.omit(as.numeric(MaturationRate))),
            SD = sd(na.omit(as.numeric(MaturationRate))),
            as_tibble_row(quantile(na.omit(as.numeric(MaturationRate))))
  ) %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = 'Total', filter(dataAll, MaturationRate >= 0 & ICSIindicator == 1),
                      N = sum(is.na(MaturationRate) == FALSE),
                      Missing = 0,
                      Mean = mean(na.omit(as.numeric(MaturationRate))),
                      SD = sd(na.omit(as.numeric(MaturationRate))),
                      as_tibble_row(quantile(na.omit(as.numeric(MaturationRate))))
  )
  )

IVFData <- dataAll %>%
  filter(ICSIindicator == 0)

#### Get N numbers for fertilisation rate IVF birth rate####
FertilisationRateIVFN <- IVFData %>%
  filter(FertilisationRate >= 0 & FertilisationRate <= 1) %>%
  group_by(EthnicityGrouping) %>%
  summarise(N = sum(is.na(FertilisationRate) == FALSE),
            Missing = 0,
            as_tibble_row(quantile(na.omit(as.numeric(FertilisationRate)))),
            Mean = mean(na.omit(as.numeric(FertilisationRate))),
            SD = sd(na.omit(as.numeric(FertilisationRate))),
            CILower = mean(na.omit(as.numeric(FertilisationRate))) -
              qt(0.975, 
                 df = (sum(is.na(FertilisationRate) == FALSE) - 1)
              ) *
              (sd(na.omit(as.numeric(FertilisationRate))) / 
                 sqrt(sum(is.na(FertilisationRate) == FALSE)))
            ,
            CIUpper = mean(na.omit(as.numeric(FertilisationRate))) +
              qt(0.975, 
                 df = (sum(is.na(FertilisationRate) == FALSE) - 1)
              ) *
              (sd(na.omit(as.numeric(FertilisationRate))) / 
                 sqrt(sum(is.na(FertilisationRate) == FALSE)))
  ) %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = 'Total', filter(IVFData, FertilisationRate >= 0 & FertilisationRate <= 1),
                      N = sum(is.na(FertilisationRate) == FALSE),
                      Missing = 0,
                      as_tibble_row(quantile(na.omit(as.numeric(FertilisationRate)))),
                      Mean = mean(na.omit(as.numeric(FertilisationRate))),
                      SD = sd(na.omit(as.numeric(FertilisationRate))),
                      CILower = mean(na.omit(as.numeric(FertilisationRate))) -
                        qt(0.975, 
                           df = (sum(is.na(FertilisationRate) == FALSE) - 1)
                        ) *
                        (sd(na.omit(as.numeric(FertilisationRate))) / 
                           sqrt(sum(is.na(FertilisationRate) == FALSE)))
                      ,
                      CIUpper = mean(na.omit(as.numeric(FertilisationRate))) +
                        qt(0.975, 
                           df = (sum(is.na(FertilisationRate) == FALSE) - 1)
                        ) *
                        (sd(na.omit(as.numeric(FertilisationRate))) / 
                           sqrt(sum(is.na(FertilisationRate) == FALSE)))
  )
  )

ICSIData <- dataAll %>%
  filter(ICSIindicator == 1)

#### Get N numbers for fertilisation rate ICSI birth rate####
FertilisationRateICSIN <- ICSIData %>%
  filter(FertilisationRateMixing >= 0 & FertilisationRateMixing <= 1) %>%
  group_by(EthnicityGrouping) %>%
  summarise(N = sum(is.na(FertilisationRateMixing) == FALSE),
            Missing = 0,
            as_tibble_row(quantile(na.omit(as.numeric(FertilisationRateMixing)))),
            Mean = mean(na.omit(as.numeric(FertilisationRateMixing))),
            SD = sd(na.omit(as.numeric(FertilisationRateMixing))),
            CILower = mean(na.omit(as.numeric(FertilisationRateMixing))) -
              qt(0.975, 
                 df = (sum(is.na(FertilisationRateMixing) == FALSE) - 1)
              ) *
              (sd(na.omit(as.numeric(FertilisationRateMixing))) / 
                 sqrt(sum(is.na(FertilisationRateMixing) == FALSE)))
            ,
            CIUpper = mean(na.omit(as.numeric(FertilisationRateMixing))) +
              qt(0.975, 
                 df = (sum(is.na(FertilisationRateMixing) == FALSE) - 1)
              ) *
              (sd(na.omit(as.numeric(FertilisationRateMixing))) / 
                 sqrt(sum(is.na(FertilisationRateMixing) == FALSE)))
  ) %>%
  mutate_at(vars(EthnicityGrouping), funs(as.character(.))) %>%
  bind_rows(summarise(EthnicityGrouping = 'Total',  filter(ICSIData, FertilisationRateMixing >= 0 & FertilisationRateMixing <= 1),
                      N = sum(is.na(FertilisationRateMixing) == FALSE),
                      Missing = 0,
                      as_tibble_row(quantile(na.omit(as.numeric(FertilisationRateMixing)))),
                      Mean = mean(na.omit(as.numeric(FertilisationRateMixing))),
                      SD = sd(na.omit(as.numeric(FertilisationRateMixing))),
                      CILower = mean(na.omit(as.numeric(FertilisationRateMixing))) -
                        qt(0.975, 
                           df = (sum(is.na(FertilisationRateMixing) == FALSE) - 1)
                        ) *
                        (sd(na.omit(as.numeric(FertilisationRateMixing))) / 
                           sqrt(sum(is.na(FertilisationRateMixing) == FALSE)))
                      ,
                      CIUpper = mean(na.omit(as.numeric(FertilisationRateMixing))) +
                        qt(0.975, 
                           df = (sum(is.na(FertilisationRateMixing) == FALSE) - 1)
                        ) *
                        (sd(na.omit(as.numeric(FertilisationRateMixing))) / 
                           sqrt(sum(is.na(FertilisationRateMixing) == FALSE)))
  )
  )
  

#### Write stats to descriptive excel file #### 
descriptiveStatisticsListResponseVariables <- list("ImplantationRate" = ImplantationRateN,
                                                   "Miscarriage" = MiscarriageN,
                                                   "Clinical Pregnancy" = ClinicalPregnancyN,
                                                   "Multiple Pregnancy" = MultiplePregnancyN,
                                                   "Live Birth" = LiveBirthN,
                                                   "Maturation Rate" = MaturationRateN,
                                                   "IVF Fertilisation Rate" = FertilisationRateIVFN,
                                                   "ICSI Fertilisation Rate" = FertilisationRateICSIN
                                                   )

write.xlsx(descriptiveStatisticsListResponseVariables, 
           file = "Descriptive statistics Response Variables.xlsx")