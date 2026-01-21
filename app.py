
import streamlit as st
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics.pairwise import cosine_similarity
import joblib

# --- Cached Data Loading and Preprocessing ---

@st.cache_data
def load_data():
    df = pd.read_csv('/content/sample_data/online_retail.csv')
    # Preprocessing steps from notebook
    df.drop_duplicates(inplace=True)
    df.dropna(subset=['CustomerID'], inplace=True)
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    df = df[(df['Quantity'] > 0) & (df['UnitPrice'] > 0)]
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    return df

@st.cache_data
def create_rfm_data(df):
    snapshot_date = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    rfm_recency = df.groupby('CustomerID')['InvoiceDate'].max().reset_index()
    rfm_recency.columns = ['CustomerID', 'LastPurchaseDate']
    rfm_recency['Recency'] = (snapshot_date - rfm_recency['LastPurchaseDate']).dt.days

    rfm_frequency = df.groupby('CustomerID')['InvoiceNo'].nunique().reset_index()
    rfm_frequency.columns = ['CustomerID', 'Frequency']

    rfm_monetary = df.groupby('CustomerID')['TotalPrice'].sum().reset_index()
    rfm_monetary.columns = ['CustomerID', 'Monetary']

    rfm = rfm_recency.merge(rfm_frequency, on='CustomerID')
    rfm = rfm.merge(rfm_monetary, on='CustomerID')
    return rfm

@st.cache_resource
def load_models():
    kmeans_model = joblib.load('kmeans_model.pkl')
    scaler = joblib.load('scaler.pkl')
    return kmeans_model, scaler

@st.cache_data
def create_similarity_matrix(df):
    user_item_matrix = df.pivot_table(index='CustomerID', columns='StockCode', values='Quantity').fillna(0)
    product_similarity_matrix = cosine_similarity(user_item_matrix.T)
    product_similarity_df = pd.DataFrame(product_similarity_matrix, index=user_item_matrix.columns, columns=user_item_matrix.columns)
    return product_similarity_df, user_item_matrix.columns.to_list(), df[['StockCode', 'Description']].drop_duplicates()


# --- Helper Functions ---

def get_product_recommendations(product_input, product_similarity_df, all_stock_codes, product_description_map, num_recommendations=5):
    # Find the StockCode for the input product_input (description)
    matched_products = product_description_map[product_description_map['Description'].str.contains(product_input, case=False, na=False)]

    if matched_products.empty:
        return f"No product found matching '{product_input}'. Please try a different name."

    # Get the StockCode of the first matched product
    input_stock_code = matched_products['StockCode'].iloc[0]

    if input_stock_code not in product_similarity_df.columns:
        return f"Similarity data not available for product '{product_input}' ({input_stock_code})."

    # Get similarity scores for the input product
    similar_products = product_similarity_df[input_stock_code].sort_values(ascending=False)

    # Filter out the input product itself and get top N recommendations
    recommended_stock_codes = similar_products.drop(input_stock_code).head(num_recommendations).index.tolist()

    recommendations = []
    for code in recommended_stock_codes:
        desc = product_description_map[product_description_map['StockCode'] == code]['Description'].iloc[0]
        recommendations.append(f"{desc} (StockCode: {code})")

    return recommendations

def predict_customer_cluster(recency, frequency, monetary, scaler, kmeans_model):
    customer_data = pd.DataFrame([[recency, frequency, monetary]], columns=['Recency', 'Frequency', 'Monetary'])
    scaled_data = scaler.transform(customer_data)
    cluster_id = kmeans_model.predict(scaled_data)[0]

    # Define cluster labels based on the analysis done in the notebook
    cluster_labels = {
        0: 'Regular (Steady purchasers but not premium)',
        1: 'At-Risk (Haven’t purchased in a long time)',
        2: 'High-Value (Regular, frequent, recent, and big spenders)',
        3: 'Occasional (Frequent & High-Spending)' # Adjusted label based on notebook analysis
    }
    return cluster_labels.get(cluster_id, 'Unknown Cluster')

# --- Streamlit App --- 
st.set_page_config(layout="wide")
st.title('Customer Segmentation & Product Recommendation App')

# Load all data and models
df = load_data()
rfm = create_rfm_data(df)
kmeans_model, scaler = load_models()
product_similarity_df, all_stock_codes, product_description_map = create_similarity_matrix(df)

tab1, tab2 = st.tabs(["Product Recommendations", "Customer Segmentation"])

with tab1:
    st.header('Product Recommendation Module')
    product_name_input = st.text_input('Enter a product name (e.g., "HEART T-LIGHT HOLDER")')

    if st.button('Get Recommendations'):
        if product_name_input:
            recommendations = get_product_recommendations(product_name_input, product_similarity_df, all_stock_codes, product_description_map)
            if isinstance(recommendations, list):
                st.subheader('Recommended Products:')
                for i, rec in enumerate(recommendations):
                    st.write(f"{i+1}. {rec}")
            else:
                st.warning(recommendations)
        else:
            st.warning('Please enter a product name to get recommendations.')

with tab2:
    st.header('Customer Segmentation Module')
    st.write('Enter RFM (Recency, Frequency, Monetary) values to predict customer segment.')

    recency = st.number_input('Recency (Days since last purchase)', min_value=0, value=50)
    frequency = st.number_input('Frequency (Number of purchases)', min_value=1, value=5)
    monetary = st.number_input('Monetary (Total spend)', min_value=0.0, value=1000.0)

    if st.button('Predict Cluster'):
        if recency is not None and frequency is not None and monetary is not None:
            cluster_label = predict_customer_cluster(recency, frequency, monetary, scaler, kmeans_model)
            st.subheader(f'Predicted Customer Segment: {cluster_label}')
        else:
            st.warning('Please fill in all RFM values.')