import time

import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd
import streamlit as st

from decision_support.resources import load_resources
from decision_support.validation import validate_alternatives
from decision_support.ml import evaluate_ml
from decision_support.topsis import evaluate_topsis
from decision_support.gemini_api import (
    create_gemini_client,
    evaluate_gemini
)


GEMINI_LABELS = {
    "Unweighted": "Ağırlıksız Gemini",
    "AHP_Weighted": "AHP ağırlıklı Gemini"
}

DISPLAY_NAMES = {
    "supplier_id": "Tedarikçi",
    "unit_cost": "Birim maliyet",
    "quality_score": "Kalite",
    "lead_time_days": "Teslimat (gün)",
    "risk_score": "Risk",
    "esg_score": "ESG",
    "Rank": "Sıra",
    "Selection_Score": "ML seçim skoru",
    "TOPSIS_Score": "TOPSIS skoru",
    "anonymous_id": "Anonim kod"
}


@st.cache_resource(show_spinner=False)
def get_resources():
    return load_resources()


def run_evaluation(data, resources, ml_names, topsis_names,
                   gemini_names, api_key, currency, unit):

    output = {
        "data": data.copy(),
        "currency": currency,
        "unit": unit,
        "ml": {},
        "topsis": {},
        "gemini": {},
        "errors": []
    }

    if ml_names:
        try:
            models = {
                name: resources["models"][name]
                for name in ml_names
            }

            output["ml"] = evaluate_ml(
                data, models, resources["features"]
            )

        except Exception as error:
            output["errors"].append(f"ML: {error}")

    if topsis_names:
        try:
            output["topsis"] = evaluate_topsis(
                data, resources["config"], methods=topsis_names
            )

        except Exception as error:
            output["errors"].append(f"TOPSIS: {error}")

    if gemini_names:

        client = None

        try:

            client = create_gemini_client(api_key)

            for index, scenario in enumerate(gemini_names):

                if index > 0:
                    time.sleep(5)

                result = evaluate_gemini(
                    data, resources["config"], scenario, client
                )

                output["gemini"][scenario] = result

                if result["status"] == "API_Error":

                    for remaining in gemini_names[index + 1:]:

                        output["gemini"][remaining] = {
                            "status": "Skipped",
                            "error": "Önceki API isteği başarısız olduğu için çalıştırılmadı."
                        }

                    break

        except Exception:

            for scenario in gemini_names:

                if scenario not in output["gemini"]:

                    output["gemini"][scenario] = {
                        "status": "API_Error",
                        "error": "Gemini değerlendirmesi tamamlanamadı."
                    }

        finally:

            if client is not None:

                try:
                    client.close()

                except Exception:
                    output["errors"].append(
                        "Gemini bağlantısı kapatılırken bir sorun oluştu."
                    )

    return output


def show_rankings(output):

    st.subheader("Son değerlendirme")

    st.caption(
        f"Para birimi: {output['currency']} | "
        f"Ölçü birimi: {output['unit']}"
    )

    st.dataframe(
        output["data"].rename(columns=DISPLAY_NAMES),
        hide_index=True,
        width="stretch"
    )

    summary = []

    for approach, results, score in [
        ("ML", output["ml"], "Selection_Score"),
        ("TOPSIS", output["topsis"], "TOPSIS_Score")
    ]:

        for name, table in results.items():

            undefined = (
                approach == "TOPSIS"
                and not table["Status"].eq("Success").all()
            )

            if undefined:

                summary.append({
                    "Yöntem": f"{approach} - {name}",
                    "Önerilen tedarikçi": "—",
                    "Durum": "Ayırt edici TOPSIS skoru hesaplanamadı."
                })

            else:

                ties = table.loc[
                    table["Is_Tied_First"], "supplier_id"
                ].tolist()

                status = (
                    "Eşit en yüksek skor: " + ", ".join(ties)
                    + " (kod sırası kuralı)"
                    if ties else "Başarılı"
                )

                summary.append({
                    "Yöntem": f"{approach} - {name}",
                    "Önerilen tedarikçi": table.iloc[0]["supplier_id"],
                    "Durum": status
                })

    for scenario, result in output["gemini"].items():

        summary.append({
            "Yöntem": GEMINI_LABELS[scenario],
            "Önerilen tedarikçi": (
                result["selected_supplier"]
                if result["status"] == "Success" else "—"
            ),
            "Durum": (
                "Başarılı" if result["status"] == "Success"
                else result["error"]
            )
        })

    if summary:

        st.subheader("Yöntemlerin seçim önerileri")

        st.dataframe(
            pd.DataFrame(summary),
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "ML olasılıkları ve TOPSIS yakınlık katsayıları farklı "
            "anlamlara sahiptir. Gemini sayısal skor üretmez. "
            "Ortak bir toplam skor hesaplanmaz."
        )

    for error in output["errors"]:
        st.warning(error)

    st.subheader("Ayrıntılı sıralamalar")

    for approach, results, score in [
        ("ML", output["ml"], "Selection_Score"),
        ("TOPSIS", output["topsis"], "TOPSIS_Score")
    ]:

        for name, table in results.items():

            with st.expander(f"{approach} - {name}"):

                if (
                    approach == "TOPSIS"
                    and not table["Status"].eq("Success").all()
                ):

                    st.info(
                        "İdeal çözümler birbirinden ayırt edilemedi. "
                        "Skor ve sıralama hesaplanmadı."
                    )

                else:

                    st.dataframe(
                        table[["Rank", "supplier_id", score]]
                        .rename(columns=DISPLAY_NAMES),
                        hide_index=True,
                        width="stretch"
                    )

                    if table["Is_Tied_First"].any():
                        st.info(
                            "Birincilikte eşit skor var. "
                            "İlk sıra tedarikçi kodu sırasıyla belirlenmiştir."
                        )

    for scenario, result in output["gemini"].items():

        with st.expander(GEMINI_LABELS[scenario]):

            if result["status"] == "Success":

                st.caption(
                    f"Model: {result['model_version'] or result['model']}"
                )

                st.dataframe(
                    result["ranking"][["Rank", "supplier_id", "anonymous_id"]]
                    .rename(columns=DISPLAY_NAMES),
                    hide_index=True,
                    width="stretch"
                )

                st.markdown("**Modelin seçim gerekçesi**")
                st.text(result["reason"])

                st.caption(
                    "Gerekçe model tarafından üretilmiştir. "
                    "Bağımsız olarak doğrulanmış bir açıklama değildir."
                )

            else:

                st.warning(result["error"])

                if result.get("error_code") is not None:
                    st.caption(f"API hata kodu: {result['error_code']}")


def get_gemini_key():
    """Read an optional local secret without exposing it to the interface."""
    try:
        key = st.secrets["GEMINI_API_KEY"]
    except (FileNotFoundError, KeyError):
        return "", "Gemini yapılandırılmamış. ML ve TOPSIS kullanılabilir."
    except Exception:
        return "", "Gemini gizli ayarları okunamadı. ML ve TOPSIS kullanılabilir."

    if (
        not isinstance(key, str)
        or not key.strip()
        or key.strip() == "BURAYA_KENDI_API_ANAHTARIN"
    ):
        return "", "Gemini yapılandırılmamış. ML ve TOPSIS kullanılabilir."

    return key.strip(), ""


def show_evaluation(resources):

    st.title("Tedarikçi Değerlendirme")

    st.caption(
        "Aynı IT satın alma talebine ait, karşılaştırılabilir "
        "tedarikçi tekliflerini girin."
    )

    api_key, gemini_message = get_gemini_key()

    count = st.selectbox(
        "Tedarikçi sayısı",
        [2, 3],
        index=1
    )

    initial = pd.DataFrame({
        "supplier_id": ["A", "B", "C"][:count],
        **{
            criterion: [np.nan] * count
            for criterion in resources["config"]["criteria"]
        }
    })

    st.write(
        "Tedarikçi kodlarını veya adlarını düzenleyin ve beş kriterin "
        "tamamını her tedarikçi için girin."
    )

    with st.form(f"evaluation_form_{count}"):

        left, right = st.columns(2)

        with left:
            currency = st.text_input("Para birimi", placeholder="Örn. TRY")

        with right:
            unit = st.text_input("Ölçü birimi", placeholder="Örn. Adet")

        data = st.data_editor(
            initial,
            hide_index=True,
            num_rows="fixed",
            width="stretch",
            column_config={
                "supplier_id": st.column_config.TextColumn(
                    "Tedarikçi", required=True
                ),
                "unit_cost": st.column_config.NumberColumn(
                    "Birim maliyet", min_value=0.0,
                    help="Sıfırdan büyük birim fiyat girin."
                ),
                "quality_score": st.column_config.NumberColumn(
                    "Kalite (0–100)", min_value=0.0, max_value=100.0
                ),
                "lead_time_days": st.column_config.NumberColumn(
                    "Teslimat (gün)", min_value=0.0
                ),
                "risk_score": st.column_config.NumberColumn(
                    "Risk (0–100)", min_value=0.0, max_value=100.0
                ),
                "esg_score": st.column_config.NumberColumn(
                    "ESG (0–100)", min_value=0.0, max_value=100.0
                )
            }
        )

        same_unit = st.checkbox(
            "Tüm teklifler aynı satın alma talebine, para birimine "
            "ve ölçü birimine aittir."
        )

        st.subheader("Değerlendirme yöntemleri")

        ml_names = st.multiselect(
            "Makine öğrenmesi modelleri",
            list(resources["models"]),
            default=list(resources["models"])
        )

        topsis_names = st.multiselect(
            "TOPSIS yöntemleri",
            list(resources["config"]["topsis_weights"]),
            default=list(resources["config"]["topsis_weights"])
        )

        if api_key:
            gemini_names = st.multiselect(
                "Gemini senaryoları (isteğe bağlı)",
                resources["config"]["gemini"]["scenarios"],
                format_func=lambda name: GEMINI_LABELS[name],
                placeholder="Gemini senaryosu seçin"
            )

            consent = st.checkbox(
                "Gemini seçtiysem anonim kriter değerlerinin "
                "Google API'ye gönderilmesini kabul ediyorum."
            )
        else:
            gemini_names = []
            consent = False
            st.info(gemini_message)

        submitted = st.form_submit_button(
            "Tedarikçileri değerlendir",
            type="primary",
            width="stretch"
        )

    if submitted:

        st.session_state.pop("last_evaluation", None)

        try:

            if not currency.strip() or not unit.strip() or not same_unit:
                raise ValueError(
                    "Para birimini, ölçü birimini ve teklif uyumunu belirtin."
                )

            if not (ml_names or topsis_names or gemini_names):
                raise ValueError("En az bir değerlendirme yöntemi seçin.")

            if gemini_names and not consent:
                raise ValueError(
                    "Gemini değerlendirmesi için veri gönderme onayı gerekiyor."
                )

            validated = validate_alternatives(data)

            with st.spinner("Tedarikçiler değerlendiriliyor..."):

                st.session_state["last_evaluation"] = run_evaluation(
                    validated, resources, ml_names, topsis_names,
                    gemini_names, api_key, currency.strip(), unit.strip()
                )

        except ValueError as error:

            st.error(str(error))

    if "last_evaluation" in st.session_state:
        show_rankings(st.session_state["last_evaluation"])


def show_home(resources):

    st.title("Tedarikçi Seçimi İçin Karar Destek Sistemi")

    st.write(
        "IT satın alma taleplerinde tedarikçi alternatiflerini "
        "makine öğrenmesi, TOPSIS ve Gemini ile değerlendirin."
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("ML modeli", len(resources["models"]))
    c2.metric("TOPSIS yöntemi", len(resources["config"]["topsis_weights"]))
    c3.metric("Gemini senaryosu", len(resources["config"]["gemini"]["scenarios"]))

    st.subheader("Değerlendirme kriterleri")

    info = resources["config"]["criterion_info"]

    st.dataframe(
        pd.DataFrame([
            {
                "Kriter": info[criterion]["name"],
                "Tercih yönü": info[criterion]["direction"]
            }
            for criterion in resources["config"]["criteria"]
        ]),
        hide_index=True,
        width="stretch"
    )

    st.info(
        "Sistem öneri sunar; nihai karar kullanıcıya aittir. "
        "Makine öğrenmesi modelleri IT kategorisindeki sınırlı "
        "tarihsel veriyle eğitilmiştir."
    )


def performance_chart(data, metric, max_value, decimals, suffix=""):
    """Plot the supplied experimental metric on its full theoretical range."""
    chart = data.sort_values(metric, ascending=False, kind="stable")
    colors = {
        "ML": "#2563A6",
        "TOPSIS": "#0F766E",
        "Gemini": "#7654A9"
    }
    labels = chart["Yaklaşım"] + " - " + chart["Yöntem"]
    values = chart[metric].to_numpy(dtype=float)
    y = np.arange(len(chart))

    fig, ax = plt.subplots(figsize=(11, 6.6))
    bars = ax.barh(
        y, values,
        color=[colors[name] for name in chart["Yaklaşım"]],
        height=0.65
    )
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlim(0, max_value)
    ax.set_xticks(np.linspace(0, max_value, 6))
    if suffix == "%":
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    ax.set_xlabel(metric)
    ax.set_axisbelow(True)
    ax.grid(axis="x", color="#E2E8F0", linewidth=0.8)
    ax.tick_params(axis="both", labelsize=10, length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for bar, value in zip(bars, values):
        label = f"{value:.{decimals}f}{suffix}"
        if value >= 0.13 * max_value:
            ax.text(
                value - 0.012 * max_value,
                bar.get_y() + bar.get_height() / 2,
                label, va="center", ha="right",
                fontsize=10, color="white", fontweight="bold"
            )
        else:
            ax.text(
                value + 0.012 * max_value,
                bar.get_y() + bar.get_height() / 2,
                label, va="center", ha="left",
                fontsize=10, color="#243247"
            )

    ax.legend(
        handles=[Patch(color=color, label=name) for name, color in colors.items()],
        loc="upper center", bbox_to_anchor=(0.5, -0.13),
        ncol=3, frameon=False, fontsize=10
    )
    fig.tight_layout()
    return fig


def show_performance(resources):

    st.title("Deneysel Performans Sonuçları")

    st.caption(
        "Daha önce tamamlanan ortak test: 31 satın alma talebi, "
        "86 tedarikçi alternatifi."
    )

    performance = resources["performance"].copy()

    performance["Method"] = performance.apply(
        lambda row: GEMINI_LABELS.get(row["Method"], row["Method"])
        if row["Approach"] == "Gemini"
        else row["Method"],
        axis=1
    )

    performance = performance.rename(columns={
        "Approach": "Yaklaşım",
        "Method": "Yöntem",
        "Number_of_Repeats": "Tekrar",
        "Total_Requests": "Talep sayısı",
        "Mean_Correct_Requests": "Ortalama uyumlu talep",
        "Request_Accuracy (%)": "Tarihsel karar uyumu (%)"
    })

    display_columns = [
        "Yaklaşım", "Yöntem", "Tekrar", "Talep sayısı",
        "Ortalama uyumlu talep", "Tarihsel karar uyumu (%)", "MRR"
    ]
    display_table = performance[display_columns].copy()

    st.dataframe(
        display_table.round(4),
        hide_index=True,
        width="stretch",
        height=500,
        column_config={
            "Ortalama uyumlu talep": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "Tarihsel karar uyumu (%)": st.column_config.NumberColumn(
                format="%.2f"
            ),
            "MRR": st.column_config.NumberColumn(format="%.4f")
        }
    )

    st.subheader("Tarihsel karar uyumu")
    st.caption("Yöntemin birinci sıraya yerleştirdiği tedarikçinin geçmiş seçimle uyum oranı.")

    fig = performance_chart(
        performance, "Tarihsel karar uyumu (%)", 100, 2, "%"
    )
    try:
        st.pyplot(fig, width="stretch")
    finally:
        plt.close(fig)

    st.subheader("Mean Reciprocal Rank (MRR)")
    st.caption("Geçmişte seçilen tedarikçinin sırasının tersinin talepler üzerindeki ortalaması.")

    fig = performance_chart(performance, "MRR", 1, 4)
    try:
        st.pyplot(fig, width="stretch")
    finally:
        plt.close(fig)

    st.caption(
        "Gemini sonuçları üç tekrarın ortalamasıdır. "
        "Bu metrikler geçmiş seçimlerle uyumu gösterir; "
        "nesnel olarak en iyi tedarikçiyi belirlediğini kanıtlamaz. "
        "Deney tasarımı ve sınırlılıkları için bitirme projesi raporuna bakınız."
    )


def main():

    st.set_page_config(
        page_title="Tedarikçi Seçimi Karar Destek Sistemi",
        page_icon="📊",
        layout="wide"
    )

    try:
        resources = get_resources()

    except Exception as error:
        st.error(f"Uygulama kaynakları yüklenemedi: {error}")
        st.stop()

    st.sidebar.title("Tedarikçi seçimi")

    page = st.sidebar.radio(
        "Sayfalar",
        [
            "Ana Sayfa",
            "Tedarikçi Değerlendirme",
            "Deneysel Performans Sonuçları"
        ]
    )

    if page == "Ana Sayfa":
        show_home(resources)

    elif page == "Tedarikçi Değerlendirme":
        show_evaluation(resources)

    else:
        show_performance(resources)


if __name__ == "__main__":
    main()
