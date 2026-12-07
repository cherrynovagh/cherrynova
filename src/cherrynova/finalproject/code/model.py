#!/usr/bin/env python3
"""
Step 4: Binary logit models of injury severity in rideshare crashes.

Research questions
    RQ1: Are rideshare crashes that occur under fatigue-risk conditions more
         likely to result in injury?  (one combined fatigue-risk variable)
    RQ2: Which fatigue-related condition carries the effect?  (the combined
         variable is replaced by its separate conditions)

Outcome (y)
    1 = injury crash (KABC: fatal, incapacitating injury, non-incapacitating injury, possible injury)
    0 = property damage only (O)
    Crashes with unknown severity are excluded.

Model
    Binary logit:  Pr(y = 1 | x) = 1 / (1 + exp(-(b0 + b'x)))
    Each coefficient is reported as an odds ratio exp(b) with its 95% confidence
    interval, p-value and average marginal effect (AME: the average change in the
    probability of injury when the condition is present).
    Each model is fitted twice:
        - the 249 rideshare crashes (Q1 = 1 in Step 2), the study population
        - all 797 keyword-matched crashes with known severity, for comparison

Explanatory variables
    Every variable is a yes/no indicator (1 = yes, 0 = no). Each one is compared
    with the crashes that do NOT have that condition (the reference group), so the
    reference group is not entered as a separate variable. For example,
    driver_male = 1 is compared with female drivers and drivers of unknown gender,
    and rural = 1 is compared with urban crashes.

    1. Fatigue-related conditions
        fatigue_risk         night (11 p.m.-7 a.m.) OR any dark lighting OR fatigued driver  [RQ1 only]
        night_11pm_7am       crash between 11 p.m. and 7 a.m.                                [RQ2 only]
        dark_lighted         dark, road lighted                                              [RQ2 only]
        dark_unlit           dark, road not lighted                                          [RQ2 only]
        dawn_dusk            dawn or dusk                                                    [RQ2 only]
        driver_fatigued      officer coded a driver asleep/fainted/fatigued, or the
                             narrative says a driver was asleep, tired or drowsy             [RQ2 only]
        (reference: daylight crashes between 7 a.m. and 11 p.m. with no fatigued driver)

    2. Crash type (reference: rear-end crashes)
        single_vehicle       one vehicle only
        angle_or_headon      angle, side-impact or head-on collision
        sideswipe            sideswipe collision
        backing_or_other     backing, non-collision, other or unknown manner
        three_plus_vehicles  three or more vehicles involved

    3. Road characteristics
        rural                rural area (reference: urban)
        interstate           interstate highway (reference: city street or other road)
        state_or_county_road state or county road (reference: city street or other road)
        speed_50plus         posted speed limit 50 mph or more (reference: under 50 mph)
        speed_unknown        speed limit not recorded
        intersection         crash related to an intersection (reference: not at an intersection)

    4. Weather and road surface
        adverse_weather_or_wet  rain, mist, fog or snow, or a wet or icy road (reference: clear and dry)

    5. Driver characteristics (the causal-unit driver, who is not always the rideshare driver)
        driver_under25       driver younger than 25 (reference: age 25-64)
        driver_65plus        driver 65 or older (reference: age 25-64)
        driver_age_unknown   age not recorded
        driver_male          male driver (reference: female or unknown gender)

    6. Time of week
        weekend              Saturday or Sunday (reference: Monday-Friday)

    7. Rideshare trip details (from the Qwen3 14B reading of the narrative, Step 2)
        rideshare_unit1      the rideshare vehicle is Unit 1, normally the at-fault unit (reference: Unit 2 or higher)
        passenger_on_board   the rideshare driver had a passenger (reference: no passenger or not stated)
        rideshare_phone      the rideshare driver was using a phone or app (reference: no phone use stated)

    Pedestrian struck is described but not entered in the models: every such
    crash was an injury crash, so its coefficient cannot be estimated.

Inputs
    care.xlsx          CARE export of the 818 keyword-matched crashes (sheet "CARE Variable Data")
    rows.json          narratives from Step 1 (extract_narratives.py)
    model_codes.jsonl  language-model answers from Step 2 (identify_rideshare_crashes.py)

Usage
    python3 model.py care.xlsx rows.json model_codes.jsonl output_folder

Output (in output_folder)
    model_results.csv  odds ratio, 95% CI, p-value and AME of every variable in every model
    model_fit.csv      observations, log-likelihood, pseudo-R2, AIC, likelihood-ratio test

Requirements
    Python 3 with pandas, numpy, openpyxl and statsmodels
"""
import json
import os
import re
import sys

import numpy as np
import pandas as pd
import statsmodels.api as sm

FATIGUE_WORDS = r"\b(asleep|fell asleep|dozed|drows\w*|tired|fatigu\w*|sleepy|nodded off)\b"

FATIGUE_RQ2 = ["night_11pm_7am", "dark_lighted", "dark_unlit", "dawn_dusk", "driver_fatigued"]
CONTROLS = [
    # 2. crash type (reference: rear end)
    "single_vehicle", "angle_or_headon", "sideswipe", "backing_or_other", "three_plus_vehicles",
    # 3. road characteristics
    "rural", "interstate", "state_or_county_road", "speed_50plus", "speed_unknown", "intersection",
    # 4. weather and road surface
    "adverse_weather_or_wet",
    # 5. driver characteristics
    "driver_under25", "driver_65plus", "driver_age_unknown", "driver_male",
    # 6. time of week
    "weekend",
    # 7. rideshare trip details from the narrative
    "rideshare_unit1", "passenger_on_board", "rideshare_phone",
]
MODELS = {
    "RQ1": ["fatigue_risk"] + CONTROLS,
    "RQ2": FATIGUE_RQ2 + CONTROLS,
}


def hour_of_day(time_text):
    """Convert CARE 'Time of Day' (e.g. '11:00 PM', '12:00 Midnight') to an hour 0-23."""
    text = str(time_text).replace("12:00 Midnight", "12:00 AM").replace("12:00 Noon", "12:00 PM")
    match = re.match(r"(\d+):00 (AM|PM)", text)
    if not match:
        return np.nan
    return int(match.group(1)) % 12 + (12 if match.group(2) == "PM" else 0)


def load_data(care_path, rows_path, codes_path):
    """Read the three input files and build one row per crash with all model variables."""
    care = pd.read_excel(care_path, sheet_name="CARE Variable Data")
    care["case"] = care["Crash Number"].astype(str).str.zfill(7)
    care = care[care["Crash Severity"] != "Unknown"].copy()          # 797 crashes with known severity

    narratives = {r["case"]: r["narrative"] for r in json.load(open(rows_path))}
    codes = {}
    for line in open(codes_path):
        record = json.loads(line)
        codes[record["case"]] = record["result"]
    llm = pd.DataFrame.from_dict(codes, orient="index").loc[care["case"]]

    X = pd.DataFrame({"case": care["case"].values})
    X["injury"] = (care["Crash Severity"] != "Property Damage Only").astype(int).values
    X["rideshare"] = (llm["Q1_RIDESHARE_STATUS"].str[0] == "1").astype(int).values

    # ---- 1. fatigue-related conditions
    hour = care["Time of Day"].map(hour_of_day).values
    light = care["Lighting Conditions"].astype(str).values
    is_dark = pd.Series(light).str.startswith("Dark").values
    X["night_11pm_7am"] = ((hour >= 23) | (hour < 7)).astype(int)
    X["dark_lighted"] = (is_dark & ~pd.Series(light).str.contains("Not Lighted").values).astype(int)
    X["dark_unlit"] = pd.Series(light).str.contains("Not Lighted").astype(int).values
    X["dawn_dusk"] = pd.Series(light).isin(["Dawn", "Dusk"]).astype(int).values
    officer_fatigue = ((care["CU Driver Condition"] == "Asleep/Fainted/Fatigued")
                       | (care["Distracted Driving Opinion"] == "Fatigued/Asleep")).values
    narrative_fatigue = np.array([bool(re.search(FATIGUE_WORDS, narratives[c], re.I)) for c in X["case"]]) \
        | (llm["Q4_FATIGUE"] != "No").values
    X["driver_fatigued"] = (officer_fatigue | narrative_fatigue).astype(int)
    X["fatigue_risk"] = ((X["night_11pm_7am"] == 1) | is_dark | (X["driver_fatigued"] == 1)).astype(int)

    # ---- 2. crash type (reference: rear end)
    manner = care["Manner of Crash"].astype(str)
    X["single_vehicle"] = manner.str.startswith("Single Vehicle").astype(int).values
    X["angle_or_headon"] = (manner.str.startswith("Side Impact") | manner.str.startswith("Angle")
                            | manner.str.startswith("Head-On")).astype(int).values
    X["sideswipe"] = manner.str.startswith("Sideswipe").astype(int).values
    X["backing_or_other"] = (manner.str.startswith("Causal Veh Backing")
                             | manner.isin(["Other", "Unknown", "Non-Collision"])).astype(int).values
    X["pedestrian_struck"] = care["First Harmful Event"].astype(str).str.contains("Non-Motorist").astype(int).values
    X["three_plus_vehicles"] = care["Number of Vehicles"].isin(["3 Vehicles", "4 Vehicles"]).astype(int).values

    # ---- 3. road characteristics
    road = care["Highway Classifications"]
    speed = pd.to_numeric(care["CU Speed Limit"].astype(str).str.extract(r"(\d+)")[0], errors="coerce")
    X["rural"] = (care["Rural or Urban"] == "Rural").astype(int).values
    X["interstate"] = (road == "Interstate").astype(int).values
    X["state_or_county_road"] = road.isin(["State", "County"]).astype(int).values
    X["speed_50plus"] = (speed >= 50).astype(int).values
    X["speed_unknown"] = speed.isna().astype(int).values
    X["intersection"] = care["Intersection Related"].astype(str).str.startswith("Yes").astype(int).values

    # ---- 4. weather and road surface
    X["adverse_weather_or_wet"] = (care["Weather"].isin(["Rain", "Mist", "Fog", "Snow"])
                                   | care["CU Roadway Condition"].isin(["Wet", "Ice", "Water Buildup"])).astype(int).values

    # ---- 5. driver characteristics
    age = pd.to_numeric(care["CU Driver Raw Age"], errors="coerce")
    X["driver_under25"] = (age < 25).astype(int).values
    X["driver_65plus"] = (age >= 65).astype(int).values
    X["driver_age_unknown"] = age.isna().astype(int).values
    X["driver_male"] = (care["CU Driver Gender"] == "Male").astype(int).values

    # ---- 6. time of week
    X["weekend"] = care["Day of the Week"].isin(["Saturday", "Sunday"]).astype(int).values

    # ---- 7. rideshare trip details from the narrative (language model)
    X["rideshare_unit1"] = (llm["Q2_RIDESHARE_UNIT"] == "Unit 1").astype(int).values
    X["passenger_on_board"] = (llm["Q3_TRIP_STATUS"] == "Passenger on board").astype(int).values
    X["rideshare_phone"] = (llm["Q5_PHONE_APP"] == "Yes - rideshare driver").astype(int).values
    return X


def fit_logit(data, variables):
    """Fit a binary logit of injury on the given variables.
    Variables present in fewer than 3 crashes (or absent in fewer than 3) are left out,
    because their coefficients cannot be estimated reliably."""
    used = [v for v in variables if 3 <= data[v].sum() <= len(data) - 3]
    model = sm.Logit(data["injury"].values, sm.add_constant(data[used].astype(float))).fit(disp=0)
    ame = model.get_margeff(at="overall", dummy=True).summary_frame()["dy/dx"]
    ci = model.conf_int()
    table = pd.DataFrame({
        "variable": used,
        "coefficient": model.params[used].values,
        "odds_ratio": np.exp(model.params[used]).values,
        "ci_low": np.exp(ci.loc[used, 0]).values,
        "ci_high": np.exp(ci.loc[used, 1]).values,
        "p_value": model.pvalues[used].values,
        "ame_percentage_points": 100 * ame[used].values,
    })
    fit = {
        "observations": int(model.nobs),
        "injury_crashes": int(data["injury"].sum()),
        "log_likelihood": model.llf,
        "pseudo_r2_mcfadden": model.prsquared,
        "aic": model.aic,
        "lr_chi2": model.llr,
        "lr_df": int(model.df_model),
        "lr_p_value": model.llr_pvalue,
    }
    return table, fit


def main():
    if len(sys.argv) != 5:
        sys.exit("Usage: python3 model.py care.xlsx rows.json model_codes.jsonl output_folder")
    care_path, rows_path, codes_path, out_folder = sys.argv[1:5]
    os.makedirs(out_folder, exist_ok=True)

    X = load_data(care_path, rows_path, codes_path)
    samples = {"rideshare_249": X[X["rideshare"] == 1], "all_797": X}

    results, fits = [], []
    for sample_name, data in samples.items():
        for model_name, variables in MODELS.items():
            table, fit = fit_logit(data, variables)
            table.insert(0, "model", model_name)
            table.insert(0, "sample", sample_name)
            results.append(table)
            fits.append({"sample": sample_name, "model": model_name, **fit})

    results = pd.concat(results, ignore_index=True)
    fits = pd.DataFrame(fits)
    results.round(4).to_csv(os.path.join(out_folder, "model_results.csv"), index=False)
    fits.round(4).to_csv(os.path.join(out_folder, "model_fit.csv"), index=False)

    # short summary on screen
    rs = X[X["rideshare"] == 1]
    print(f"Rideshare crashes: {len(rs)} ({rs['injury'].sum()} injury); all crashes: {len(X)} ({X['injury'].sum()} injury)")
    print(f"Fatigue-risk conditions: {rs['fatigue_risk'].sum()} rideshare crashes\n")
    print(fits.round(3).to_string(index=False))
    print("\nFatigue-related odds ratios (95% CI):")
    fatigue = results[results["variable"].isin(["fatigue_risk"] + FATIGUE_RQ2)]
    for _, r in fatigue.iterrows():
        print(f"  {r['sample']:14s} {r['model']}  {r['variable']:16s} OR {r['odds_ratio']:.2f} "
              f"({r['ci_low']:.2f}-{r['ci_high']:.2f})  p = {r['p_value']:.3f}")


if __name__ == "__main__":
    main()
