from itertools import product
import logging
import os

import pandas as pd
from sklearn.feature_selection import SelectKBest
from transcendent.classifiers.lightgbm_margin import LGBWMarginNCM
from transcendent.classifiers.lightgbm_p import LGBWProbNCM
from transcendent.classifiers.random_forest import RandomForestWProxNCM
import transcendent.calibration as calibration
from transcendent.classifiers.random_forest_p import RandomForestWProbNCM
import transcendent.data as data
import transcendent.scores as scores
import transcendent.utils as utils
import transcendent.thresholding as thresholding
import numpy as np


def col_name_to_int(df, f):
    return [f[col] for col in df.columns]


def main():
    # ---------------------------------------- #
    # 0. Prelude                               #
    # ---------------------------------------- #
    args = utils.parse_args()
    utils.configure_logger()

    logging.info("This is ICE - only compute test pvals with cal ncms")

    # Load Full Dataset with Malware features and Malware families
    base_dataset_path = os.getenv("BASE_DATASET_PATH")
    load_data_frame = lambda filename: data.load_cached_data(
        os.path.join(base_dataset_path, filename)
    )
    X_proper_train, y_proper_train = (
        load_data_frame("X_proper_train.pkl"),
        load_data_frame("y_proper_train.pkl"),
    )
    X_cal, y_cal = load_data_frame("X_cal.pkl"), load_data_frame("y_cal.pkl")
    X_train, y_train = load_data_frame("X_train.pkl"), load_data_frame("y_train.pkl")
    X_test, y_test = load_data_frame("X_test.pkl"), load_data_frame("y_test.pkl")

    filter_novel_mask = y_cal.isin(y_proper_train)
    X_cal, y_cal = X_cal[filter_novel_mask], y_cal[filter_novel_mask]

    # Encode column names as integers (for lightgbm training)
    mapper = {col: i for i, col in enumerate(X_train.columns)}
    X_proper_train.columns, X_cal.columns, X_train.columns, X_test.columns = (
        col_name_to_int(X_proper_train, mapper),
        col_name_to_int(X_cal, mapper),
        col_name_to_int(X_train, mapper),
        col_name_to_int(X_test, mapper),
    )

    # Perform dimensionality reduction if needed
    if X_train.shape[1] > 10_000:
        sel = SelectKBest(k=10_000)
        idx = X_train.index
        X_train = sel.fit_transform(X_train, y_train)
        X_train = pd.DataFrame(X_train, index=idx)
        print("X_train shape after feature selection:", X_train.shape)
        X_proper_train = sel.transform(X_proper_train)
        X_cal = sel.transform(X_cal)
        X_test = sel.transform(X_test)

    logging.info(
        f"Loaded: proper_train/cal: {(X_proper_train.shape, X_cal.shape)}"
        + f"and train/test: {(X_train.shape, y_train.shape)}"
    )

    # Encode family as integers (for lightgbm training and RF NCM computation)
    all_labels = {l: i for i, l in enumerate(pd.concat([y_train, y_test]).unique())}

    map_label_to_int = lambda yy, labels: pd.Series(
        yy.map(lambda i: labels[i]), index=yy.index
    )
    unique_proper_train = {l: i for i, l in enumerate(y_proper_train.unique())}
    y_proper_train, y_cal = (
        map_label_to_int(y_proper_train, unique_proper_train),
        map_label_to_int(y_cal, unique_proper_train),
    )
    y_train, y_test = (
        map_label_to_int(y_train, all_labels),
        map_label_to_int(y_test, all_labels),
    )

    assert sorted(y_proper_train.unique()) == list(range(len(y_proper_train.unique())))

    rnd_seed = 42

    pe_dataset_type = os.getenv("PE_DATASET_TYPE")
    feature_type = os.getenv("FEATURE_TYPE")
    saved_data_folder = os.path.join("models", pe_dataset_type, feature_type)

    # ---------------------------------------- #
    # 1. Calibration                           #
    # ---------------------------------------- #

    logging.info("Training calibration set...")

    # LightGBM params
    lightgbm_args = {
        "boosting": "gbdt",
        "metric": "multi_logloss",
        "objective": "multiclass",
        "num_class": len(np.unique(y_proper_train)),
        "verbose": -1,
        "model_filename": os.path.join(saved_data_folder, "cal_models", f"lgb.pkl"),
    }
    gb_grid_search = data.load_cached_data(
        f"best_hyp/gs_cv_lgb_{pe_dataset_type}_post_{feature_type}_dupl_time_split_f1_macro.pkl"
    )
    num_rounds = len(gb_grid_search[0][f"valid f1_macro-mean"])

    best_params = {
        "num_iterations": num_rounds,
        "learning_rate": 0.01,
        "feature_fraction": 1.0,
        "bagging_fraction": 0.8,
    }
    lightgbm_args.update(best_params)
    logging.info(f"Best parameters for mean_test_f1_macro: {lightgbm_args}")

    # RF params
    rf_args = {
        "n_jobs": 20,
        "random_state": rnd_seed,
        "model_filename": os.path.join(saved_data_folder, "cal_models", "rf.pkl"),
    }
    cv_name = f"best_hyp/gs_cv_rf_{pe_dataset_type}_post_{feature_type}_dupl_time_split_f1_macro.pkl"
    gs_cv_rf = data.load_cached_data(cv_name)
    rf_args.update(gs_cv_rf["best_params"])

    models = [
        RandomForestWProxNCM(**rf_args),
        RandomForestWProbNCM(**rf_args),
        LGBWMarginNCM(**lightgbm_args),
        LGBWProbNCM(**lightgbm_args),
    ]

    pval_t = {}
    perf = {}
    for model in models:
        model_name = model.__class__.__name__.lower()
        logging.info("Calibrating model: {}".format(model_name))
        saved_data_folder_model = os.path.join(saved_data_folder, model_name)
        cal_results_name = os.path.join(saved_data_folder_model, "cal_results.pkl")

        # Compute and Save calibration NCMs and p-values
        # if not os.path.exists(cal_results_name):
        cal_results_dict = calibration.train_calibration_ice(
            model=model,
            X_proper_train=X_proper_train,
            X_cal=X_cal,
            y_proper_train=y_proper_train,
            y_cal=y_cal,
            saved_data_folder=saved_data_folder_model,
        )
        data.cache_data(cal_results_dict, cal_results_name)
        # else:
        #    cal_results_dict = data.load_cached_data(cal_results_name)

        # Print model performance on X_proper_train, and X_cal
        y_cal_predict = model.predict(X_cal)
        y_proper_train_predict = model.predict(X_proper_train)

        # print(f"{model_name} classification performance on PROPER TRAINING set")
        (f1, prec, rec) = utils.print_clf_perf_multiclass(
            y_proper_train, y_proper_train_predict
        )
        perf[model_name] = {}
        perf[model_name]["proper_train"] = (f1, prec, rec)
        # print(f"{model_name} classification performance on CALIBRATION set")
        (f1, prec, rec) = utils.print_clf_perf_multiclass(y_cal, y_cal_predict)
        perf[model_name]["cal"] = (f1, prec, rec)

        p_value_cal_dist = pd.DataFrame(
            {
                "cal_cred": cal_results_dict["cred_p_val_cal"],
                "cal_ncms": cal_results_dict["ncms_cal"],
                "Correct prediction": y_cal == y_cal_predict,
                "y_cal": y_cal,
                "y_cal_predict": y_cal_predict,
            }
        )
        # Find the best p-value threshold, shared between all classes
        threshold, max_f1, fpr, fnr, precision, recall = (
            thresholding.find_best_threshold(
                p_value_cal_dist=p_value_cal_dist,
                model_name=model_name,
                saved_data_folder=saved_data_folder,
            )
        )
        pval_t[model_name] = threshold
        perf[model_name]["cal_threshold"] = (
            threshold,
            max_f1,
            precision,
            recall,
        )

    data.cache_data(
        pval_t, os.path.join(saved_data_folder, "pval_thresholds_final.pkl")
    )

    # ---------------------------------------- #
    # 3. Generate 'Full' Model for Deployment  #
    # ---------------------------------------- #

    logging.info("Beginning TEST phase.")
    logging.info("Training model on full training set...")

    # Adjust LightGBM and RF params
    lightgbm_args["model_filename"] = os.path.join(
        saved_data_folder, "test_models", f"lgb.pkl"
    )
    lightgbm_args["num_class"] = len(np.unique(y_train))
    rf_args["model_filename"] = os.path.join(saved_data_folder, "test_models", "rf.pkl")

    models = [
        RandomForestWProxNCM(**rf_args),
        RandomForestWProbNCM(**rf_args),
        LGBWMarginNCM(**lightgbm_args),
        LGBWProbNCM(**lightgbm_args),
    ]
    for model in models:
        model_name = model.__class__.__name__.lower()

        filename_test_pvalues = "p_vals_ncms_rf_full_test.p"
        filename_test_pvalues = os.path.join(
            saved_data_folder, model_name, filename_test_pvalues
        )

        # if not os.path.exists(filename_test_pvalues):
        model.fit(X_train, y_train)
        y_train_pred, y_test_pred = (
            model.predict(X_train),
            model.predict(X_test),
        )
        # print(f"{model_name} classification performance on TRAINING set")
        perf[model_name]["train"] = utils.print_clf_perf_multiclass(
            y_train, y_train_pred
        )
        # print(f"{model_name} classification performance on TESTING set")
        perf[model_name]["test"] = utils.print_clf_perf_multiclass(y_test, y_test_pred)

        logging.info("Getting NCMs for train")
        ncms_train = model.ncm(X_train, y_train)

        logging.info("Getting NCMs for test")
        ncms_test = model.ncm(X_test, y_test_pred)

        filename_test_ncms = "ncms_rf_full_test.p"
        filename_test_ncms = os.path.join(
            saved_data_folder, model_name, filename_test_ncms
        )

        data.cache_data(ncms_test, filename_test_ncms)

        # Compute and Save testing set NCMs and p-values
        p_val_test_dict = scores.compute_p_values_cred_and_conf(
            clf=model,
            train_ncms=ncms_train,
            y_train=y_train,
            test_ncms=ncms_test,
            y_test=y_test_pred,
            X_test=X_test,
        )

        save_dict = {
            "cred": p_val_test_dict["cred"],
            "conf": p_val_test_dict["conf"],
            "ncm": ncms_test,
            "Correct prediction": y_test_pred == y_test,
            "y_test": y_test,
            "y_test_pred": y_test_pred,
        }
        data.cache_data(save_dict, filename_test_pvalues)
        # save_dict = data.load_cached_data(filename_test_pvalues)
        # else:
        #     save_dict = data.load_cached_data(filename_test_pvalues)

        # Print p-value threshold performance on the testing set
        max_f1, fpr, fnr, precision, recall = thresholding.print_pval_threshold_perf(
            save_dict=save_dict,
            pval=pval_t[model_name],
            fig_name=os.path.join(
                saved_data_folder, f"cred_dist_test_{model_name}_violin.png"
            ),
        )
        perf[model_name]["test_threshold"] = (max_f1, precision, recall)
    utils.print_perf_multiclass(perf)


def package_cred_conf(cred_values, conf_values, criteria):
    package = {}

    if "cred" in criteria:
        package["cred"] = cred_values
    if "conf" in criteria:
        package["conf"] = conf_values

    return package


if __name__ == "__main__":
    main()
