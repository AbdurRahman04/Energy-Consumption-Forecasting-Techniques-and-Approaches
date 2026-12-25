# Results and provenance

The archived source is the repository at revision [794bf85](https://github.com/AbdurRahman04/Energy-Consumption-Forecasting-Techniques-and-Approaches/tree/794bf85f52d8cd25378df1ba7dbdb36a139c55c5). The new summary uses the historical records in `Team1.csv`. It agrees with `Team1 original data.csv` and reproduces the six lag columns in `Team1_2.csv` and `Team1_3.csv`.

| Output | Meaning |
| :--- | :--- |
| [scenario_predictions.csv](scenario_predictions.csv) | All 100 input rows from `forcast.csv`, the stored forecasts, and new estimates from the calendar and appliances MLP fitted to all 1,008 historical observations. |
| [holdout_predictions.csv](holdout_predictions.csv) | The actual and predicted consumption for each of the 201 held out rows. |
| [holdout_metrics.csv](holdout_metrics.csv) | Mean absolute error and root mean square error for the six benchmark methods, in kWh. |

The scenario rows are supplied input combinations. The stored forecast export contains model outputs without corresponding measured energy values. The explorer preserves the raw predictions, including negative values. The notebook shows the saved predictions and the fresh replay together with distinct labels.

The fresh benchmark orders observations as in the CSV, builds six strictly earlier lags, trains on the first 801 eligible rows, and evaluates on the final 201. Persistence uses the preceding reading. Linear regression uses the combined inputs. SVD regression fits a five component basis on standardized training inputs only. The neural model variants use calendar and appliance fields, six lags, or their combination. The calendar and hybrid models condition on the appliance count supplied for the target row.

All three neural variants use two hidden layers of 50 ReLU units, Xavier normal weights, full batch Adam at 0.01, and 100 epochs as in the [archived notebook](../Code_01.ipynb). The rerun adds a fixed seed and standardization estimated from the training data. The archived experiment used a random split. It reports a different evaluation setting from the new holdout. The new output was generated with PyTorch 2.7.1 on CPU.
