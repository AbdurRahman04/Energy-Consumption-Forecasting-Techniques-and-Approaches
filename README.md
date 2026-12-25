# Energy Consumption Forecasting

A household energy forecasting project comparing regression, singular value decomposition (SVD), and neural networks. Explore the 100 original saved forecasts or compare models on the final 201 eligible recorded readings.

[![Open in Google Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AbdurRahman04/Energy-Consumption-Forecasting-Techniques-and-Approaches/blob/main/Energy_Forecasting.ipynb)

**[Open the interactive dashboard](https://abdurrahman04.github.io/Energy-Consumption-Forecasting-Techniques-and-Approaches/)**

[![Animated preview of saved forecasts and the holdout comparison](docs/energy-forecast-preview.gif)](https://abdurrahman04.github.io/Energy-Consumption-Forecasting-Techniques-and-Approaches/)

| Resource | Contents |
| :--- | :--- |
| [Project report source](NLA%20Project.tex) | The original LaTeX report, with figures and references in the repository root. |
| [Colab notebook](Energy_Forecasting.ipynb) | Replay the saved scenario predictions and rerun persistence, linear regression, SVD regression, and the three neural network variants. |
| [Original readings](Team1.csv) · [Saved forecasts](forcast.csv) | 1,008 recorded energy readings and 100 saved model outputs with their input combinations. |
| [Results and provenance](results/README.md) | Fresh prediction outputs, evaluation protocol, and model scores. |
| [Archived modeling notebook](Code_01.ipynb) · [Archived exploratory notebook](EDA.ipynb) | The project’s original analysis and saved notebook outputs. |

## Explore and rerun

Use **Saved forecasts** to replay the original scenario estimates alongside a seeded calendar MLP rerun on the same inputs. Use **Holdout comparison** to switch between six methods and see their estimates and errors against recorded readings. The timing control works in both views.

In the chronological benchmark, linear regression had the lowest RMSE (**0.3136 kWh**) and the hybrid MLP had the lowest MAE (**0.1863 kWh**). These are results from the same 201 held out readings. The benchmark uses earlier observed values for the one step lag models.

Open the notebook and choose **Runtime → Run all**. The notebook runs on a CPU with Python, NumPy, pandas, Matplotlib, and PyTorch. The page can also be opened locally from `docs/index.html`.
