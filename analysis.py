import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
import re

# Set a clean plot style for all visualizations
sns.set_style("whitegrid")

# --- Part 1 & 2: Data Loading and Cleaning (Business Logic) ---
# This function is responsible for the core data operations.
# It should not contain any Streamlit (st.) commands.
@st.cache_data
def load_and_clean_data(file_path, nrows=100000):
    """
    Loads and cleans the CORD-19 metadata dataset. This function is
    cached to prevent re-running on every user interaction.
    """
    try:
        df = pd.read_csv(file_path, nrows=nrows)
        
        # Clean the data
        # Drop rows with missing 'title', 'abstract', or 'publish_time'
        df.dropna(subset=['title', 'abstract', 'publish_time'], inplace=True)

        # Convert 'publish_time' to datetime and extract the year
        df['publish_time'] = pd.to_datetime(df['publish_time'], errors='coerce')
        df.dropna(subset=['publish_time'], inplace=True)
        df['year'] = df['publish_time'].dt.year

        # Fill missing values in 'journal' and 'source_x'
        df['journal'].fillna('Unknown', inplace=True)
        df['source_x'].fillna('Unknown', inplace=True)

        return df

    except FileNotFoundError:
        return None
    except Exception as e:
        return None

# --- Part 3: Data Analysis and Visualization Functions (Pure Functions) ---
# These functions now return a matplotlib figure instead of displaying it.
# This keeps them independent of Streamlit.

def get_publications_by_year_plot(df):
    """
    Generates a plot of papers published over time.
    Returns the matplotlib figure object.
    """
    year_counts = df['year'].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(10, 6))
    year_counts.plot(kind='line', marker='o', ax=ax, color='skyblue')
    ax.set_title('Number of Publications by Year', fontsize=16)
    ax.set_xlabel('Year', fontsize=12)
    ax.set_ylabel('Number of Papers', fontsize=12)
    ax.grid(True)
    return fig

def get_top_journals_plot(df, n=10):
    """
    Generates a plot of the top N publishing journals.
    Returns the matplotlib figure object.
    """
    top_journals = df['journal'].value_counts().nlargest(n)
    fig, ax = plt.subplots(figsize=(12, 8))
    sns.barplot(x=top_journals.values, y=top_journals.index, ax=ax, palette="viridis")
    ax.set_title(f'Top {n} Journals Publishing COVID-19 Research', fontsize=16)
    ax.set_xlabel('Number of Papers', fontsize=12)
    ax.set_ylabel('Journal', fontsize=12)
    return fig

def get_word_frequency_plot(df):
    """
    Generates a plot of most frequent words in paper titles.
    Returns the matplotlib figure object.
    """
    all_titles = ' '.join(df['title'].str.lower().tolist())
    words = re.findall(r'\b\w+\b', all_titles)
    stop_words = set(['the', 'a', 'an', 'in', 'of', 'and', 'for', 'with', 'on', 'is', 'as', 'to', 'from', 'by', 'are', 'review', 'analysis', 'study', 'case'])
    filtered_words = [word for word in words if word not in stop_words and len(word) > 2]
    word_counts = Counter(filtered_words).most_common(20)
    
    words_df = pd.DataFrame(word_counts, columns=['word', 'count'])
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x='count', y='word', data=words_df, palette='magma')
    ax.set_title('Top 20 Most Frequent Words in Paper Titles', fontsize=16)
    ax.set_xlabel('Frequency', fontsize=12)
    ax.set_ylabel('Word', fontsize=12)
    return fig

def get_source_distribution_plot(df):
    """
    Generates a pie chart of paper distribution by source.
    Returns the matplotlib figure object.
    """
    source_counts = df['source_x'].value_counts()
    fig, ax = plt.subplots(figsize=(10, 8))
    ax.pie(source_counts, labels=source_counts.index, autopct='%1.1f%%', startangle=90, colors=sns.color_palette("Set2"))
    ax.axis('equal')  # Ensures the pie chart is circular
    ax.set_title('Paper Count Distribution by Source', fontsize=16)
    return fig

# --- Part 4: Streamlit Application Layout (Presentation Layer) ---
# This section handles all user interface elements and calls the analysis
# functions to get data and plots to display.
st.title("CORD-19 Research Data Explorer")
st.markdown("### A simple web application to explore COVID-19 research papers")

# Sidebar for controls
st.sidebar.header("Settings")
uploaded_file = st.sidebar.file_uploader("Upload metadata.csv file", type="csv")

# Main content area
if uploaded_file:
    # Use st.spinner to show a loading message
    with st.spinner('Loading and cleaning data...'):
        df = load_and_clean_data(uploaded_file)
        
    if df is not None:
        st.success(f"Successfully loaded and cleaned {len(df)} rows.")
        st.write("---")
        
        # Display key metrics
        st.subheader("Key Findings")
        col1, col2 = st.columns(2)
        col1.metric("Total Papers Analyzed", len(df))
        col2.metric("Total Unique Journals", df['journal'].nunique())
        
        # Add a section to show a sample of the data
        st.subheader("Data Sample")
        st.write("Here is a sample of the cleaned data:")
        st.dataframe(df[['title', 'journal', 'publish_time', 'abstract']].sample(5))

        st.write("---")
        
        # Display visualizations by calling the functions and then passing the
        # returned figure to st.pyplot()
        st.subheader("Papers Published Over Time")
        st.pyplot(get_publications_by_year_plot(df))
        st.write("---")
        
        st.subheader("Top Publishing Journals")
        st.pyplot(get_top_journals_plot(df))
        st.write("---")
        
        st.subheader("Most Frequent Words in Paper Titles")
        st.pyplot(get_word_frequency_plot(df))
        st.write("---")
        
        st.subheader("Distribution of Papers by Source")
        st.pyplot(get_source_distribution_plot(df))
        
        st.write("---")
        st.markdown("### Reflection and Findings")
        st.markdown("""
        - The number of publications surged in the initial years of the pandemic.
        - The analysis of frequent words in titles provides a quick overview of the key topics being researched.
        - The source distribution shows which repositories are most active in publishing this research.
        """)
    else:
        st.error("Error: The file could not be processed. Please check the file format or contents.")

else:
    st.info("Please upload the `metadata.csv` file from the CORD-19 dataset in the sidebar to get started.")
