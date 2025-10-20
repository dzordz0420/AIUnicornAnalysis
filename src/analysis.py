import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from matplotlib.pyplot import xlabel
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA
from sklearn.metrics.pairwise import manhattan_distances
from scipy.spatial.distance import cdist
import warnings
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb
warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 1000)

# Load the dataset
df = pd.read_csv(r'C:\Users\dzord\PycharmProjects\AIFirstAttemtp\data\Unicorn_Companies.csv')


# Data cleaning and preparation
def prepare_data(df):
    # Clean valuation column
    df['Valuation ($B)'] = df['Valuation'].str.replace('$', '').str.replace('B', '').astype(float)

    # Clean funding column
    def clean_funding(x):
        if pd.isna(x) or x == 'Unknown':
            return 0
        x = str(x).upper()
        if 'M' in x:
            return float(x.replace('M', '').replace('$', '')) / 1000
        elif 'B' in x:
            return float(x.replace('B', '').replace('$', ''))
        else:
            return float(x.replace('$', '')) / 1000000000 if '$' in x else float(x) / 1000000000

    df['Funding ($B)'] = df['Funding'].apply(clean_funding)

    # Calculate ROI
    df['ROI'] = (df['Valuation ($B)'] - df['Funding ($B)']) / df['Funding ($B)']
    df['ROI'] = df['ROI'].replace([np.inf, -np.inf], 0)
    df['ROI'] = df['ROI'].fillna(0)

    # Calculate speed to unicorn
    df['Date Joined'] = pd.to_datetime(df['Date Joined'])
    df['Year Joined'] = df['Date Joined'].dt.year
    df['Speed to Unicorn (years)'] = df['Year Joined'] - df['Year Founded']
    df['Speed to Unicorn (years)'] = df['Speed to Unicorn (years)'].clip(lower=0)

    return df


df = prepare_data(df)
print(f"Dataset shape: {df.shape}")
print(df[['Company', 'Valuation ($B)', 'Funding ($B)', 'ROI', 'Speed to Unicorn (years)']].head())

def analyze_roi_leaders(df):
    # Filter companies with valid ROI
    roi_df = df[df['Funding ($B)'] > 0].copy()
    roi_df = roi_df[roi_df['ROI'] > 0]  # Only positive ROI

    roi_leaders = roi_df.nlargest(15, 'ROI')[['Company', 'Industry', 'Country', 'ROI', 'Valuation ($B)']]

    print("\n" + "ROI LEADERS SUMMARY")
    print("-" * 50)
    print(f"Total companies analyzed with valid ROI data: {len(df[df['Funding ($B)'] > 0])}")
    print(f"Top 15 ROI performers identified")
    print(f"Highest ROI multiple: {roi_leaders['ROI'].max():.1f}x")
    print(f"Average ROI of leaders: {roi_leaders['ROI'].mean():.1f}x")

    print("\n" + "TOP ROI PERFORMERS")
    print("-" * 30)
    for i, (_, company) in enumerate(roi_leaders.iterrows(), 1):
        print(
            f"{i:2d}. {company['Company']:<25} | ROI: {company['ROI']:>5.1f}x | Industry: {company['Industry']} | Valuation: ${company['Valuation ($B)']:.1f}B")


    plt.figure(figsize=(14, 8))
    bars = plt.barh(roi_leaders['Company'], roi_leaders['ROI'], color='skyblue')
    plt.xlabel('ROI (Multiple)', fontsize=12)
    plt.title('Top 15 ROI Leaders Among Unicorn Companies', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()

    # Add value labels
    for bar in bars:
        width = bar.get_width()
        plt.text(width, bar.get_y() + bar.get_height() / 2,
                 f'{width:.1f}x', ha='left', va='center', fontweight='bold')

    plt.tight_layout()
    plt.show()

    return roi_leaders


def analyze_speed_to_unicorn(df):

    fast_unicorns = df.nsmallest(15, 'Speed to Unicorn (years)')[
        ['Company', 'Speed to Unicorn (years)', 'Industry', 'Country']]

    print("\n" + " FASTEST UNICORNS SUMMARY")
    print("-" * 40)
    print(f"Fastest time to unicorn status: {fast_unicorns['Speed to Unicorn (years)'].min():.1f} years")
    print(f"Average time for fastest 15: {fast_unicorns['Speed to Unicorn (years)'].mean():.1f} years")
    print(f"Median time across all companies: {df['Speed to Unicorn (years)'].median():.1f} years")

    print("\n" + " TOP 15 FASTEST UNICORNS")
    print("-" * 30)
    for i, (_, company) in enumerate(fast_unicorns.iterrows(), 1):
        print(
            f"{i:2d}. {company['Company']:<25} | Speed: {company['Speed to Unicorn (years)']:>4.1f} years | Industry: {company['Industry']} | Country: {company['Country']}")

    # Create speed categories for pie chart
    def get_speed_category(years):
        if years <= 1:
            return "0-1 years"
        elif years <= 2:
            return "1-2 years"
        elif years <= 3:
            return "2-3 years"
        elif years <= 4:
            return "3-4 years"
        elif years <= 5:
            return "4-5 years"
        else:
            return "5+ years"

    df['Speed Category'] = df['Speed to Unicorn (years)'].apply(get_speed_category)
    speed_counts = df['Speed Category'].value_counts()

    # Create pie chart
    plt.figure(figsize=(12, 8))
    colors = ['#ff9999', '#66b3ff', '#99ff99', '#ffcc99', '#ff99cc', '#c2c2f0']
    wedges, texts, autotexts = plt.pie(speed_counts.values, labels=speed_counts.index, autopct='%1.1f%%',
                                       colors=colors, startangle=90)

    # Enhance the pie chart
    plt.title('Distribution of Companies by Time to Reach Unicorn Status', fontsize=14, fontweight='bold', pad=20)

    # Make the percentages and labels more readable
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontweight('bold')
        autotext.set_fontsize(10)

    for text in texts:
        text.set_fontsize(10)

    # Add legend with company examples for fastest categories
    plt.figtext(0.02, 0.02,
                "Fastest Companies Examples:\n" +
                "\n".join([f"• {row['Company']} ({row['Speed to Unicorn (years)']:.1f} years)"
                           for i, (_, row) in enumerate(fast_unicorns.head(5).iterrows())]),
                fontsize=9, bbox=dict(boxstyle="round,pad=0.5", facecolor="lightgray"))

    plt.tight_layout()
    plt.show()

    # Print detailed breakdown
    print("\n" + " SPEED DISTRIBUTION BREAKDOWN")
    print("-" * 35)
    for category, count in speed_counts.items():
        percentage = (count / len(df)) * 100
        print(f"{category:<12}: {count:>3} companies ({percentage:.1f}%)")

        # Show 2-3 examples for each category
        examples = df[df['Speed Category'] == category].head(3)['Company'].tolist()
        if examples:
            print(f"             Examples: {', '.join(examples)}")

    return fast_unicorns


def analyze_geographic_distribution(df):
    # Continent distribution
    continent_dist = df['Continent'].value_counts()

    print("\n" + "GEOGRAPHIC SUMMARY")
    print("-" * 25)
    print(f"Total continents represented: {len(continent_dist)}")
    print(f"Dominant continent: {continent_dist.index[0]} ({continent_dist.iloc[0]} companies)")

    print("\n" + "TOP CONTINENTS")
    print("-" * 15)
    for i, (continent, count) in enumerate(continent_dist.items(), 1):
        percentage = (count / len(df)) * 100
        print(f"{i}. {continent:<15} | {count:>3} companies | {percentage:>5.1f}%")

    plt.figure(figsize=(10, 6))
    plt.pie(continent_dist.values, labels=continent_dist.index, autopct='%1.1f%%', startangle=90)
    plt.title('Unicorn Distribution by Continent', fontsize=14, fontweight='bold')
    plt.axis('equal')
    plt.tight_layout()
    plt.show()

    # Country distribution
    country_dist = df['Country'].value_counts().head(15)

    print("\n" + "GEOGRAPHIC SUMMARY")
    print("-" * 25)
    print(f"Total countries represented: {df['Country'].nunique()}")
    print(f"Dominant country: {country_dist.index[0]} ({country_dist.iloc[0]} companies)")

    print("\n" + "TOP 15 COUNTRIES")
    print("-" * 18)
    for i, (country, count) in enumerate(country_dist.items(), 1):
        percentage = (count / len(df)) * 100
        print(f"{i:2d}. {country:<20} | {count:>3} companies | {percentage:>5.1f}%")

    plt.figure(figsize=(14, 8))
    country_dist.plot(kind='bar', color='orange')
    plt.title('Geographic Distribution of Unicorn Companies (Top 15 Countries)', fontsize=14, fontweight='bold')
    plt.xlabel('Country', fontsize=12)
    plt.ylabel('Number of Unicorns', fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()

    # City distribution
    city_dist = df['City'].value_counts().head(15)

    print("\n" + "GEOGRAPHIC SUMMARY")
    print("-" * 25)
    print(f"Total cities represented: {df['City'].nunique()}")
    print(f"Dominant city: {city_dist.index[0]} ({city_dist.iloc[0]} companies)")

    print("\n" + "TOP 15 CITIES")
    print("-" * 16)
    for i, (city, count) in enumerate(city_dist.items(), 1):
        percentage = (count / len(df)) * 100
        print(f"{i:2d}. {city:<25} | {count:>3} companies | {percentage:>5.1f}%")

    plt.figure(figsize=(14, 8))
    city_dist.plot(kind='bar', color='orange')
    plt.title('Geographic Distribution of Unicorn Companies (Top 15 Cities)', fontsize=14, fontweight='bold')
    plt.xlabel('City', fontsize=12)
    plt.ylabel('Number of Unicorns', fontsize=12)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    return continent_dist, country_dist, city_dist

def analyze_investor_impact(df):
  # Extract all investors and their frequencies
    all_investors = []
    for investors in df['Select Investors']:
        investor_list = extract_investors(investors)
        all_investors.extend(investor_list)

    # Count investor appearances
    investor_counts = Counter(all_investors)

    # Get top 30 most frequent investors
    top_investors = investor_counts.most_common(30)

    # Create a mapping of investors to the cities where they invest
    investor_cities = {}
    for _, row in df.iterrows():
        investors = extract_investors(row['Select Investors'])
        city = row['City']
        country = row['Country']

        for investor in investors:
            key = investor
            if key not in investor_cities:
                investor_cities[key] = []
            investor_cities[key].append(f"{city}, {country}")

    # For each top investor, get their most common investment city
    top_investor_cities = {}
    for investor, count in top_investors:
        if investor in investor_cities:
            city_counts = Counter(investor_cities[investor])
            most_common_city = city_counts.most_common(1)[0][0] if city_counts else "Unknown"
            top_investor_cities[investor] = {
                'count': count,
                'primary_city': most_common_city,
                'all_cities': list(set(investor_cities[investor]))
            }

    # Create a DataFrame for visualization
    city_data = []
    for investor, info in top_investor_cities.items():
        city_parts = info['primary_city'].split(', ')
        city = city_parts[0]
        country = city_parts[1] if len(city_parts) > 1 else "Unknown"

        city_data.append({
            'Investor': investor,
            'Investment Count': info['count'],
            'Primary City': city,
            'Country': country,
            'All Cities': ', '.join(info['all_cities'][:3]) + ('...' if len(info['all_cities']) > 3 else '')
        })

    city_df = pd.DataFrame(city_data)

    # Group by city to see which cities have the most top investors
    city_summary = city_df.groupby(['Primary City', 'Country']).agg({
        'Investment Count': 'sum',
        'Investor': 'count'
    }).reset_index()
    city_summary.columns = ['City', 'Country', 'Total Investments', 'Number of Top Investors']
    city_summary = city_summary.sort_values('Total Investments', ascending=False)

    print("Cities with the Most Impactful Investors (Based on Investment Frequency)")
    print("=" * 70)
    print(f"{'City':<20} {'Country':<15} {'Top Investors':<12} {'Total Investments':<18}")
    print("-" * 70)

    for _, row in city_summary.head(15).iterrows():
        print(
            f"{row['City']:<20} {row['Country']:<15} {row['Number of Top Investors']:<12} {row['Total Investments']:<18}")

    # Visualization 1: Top cities by number of influential investors
    plt.figure(figsize=(12, 8))
    top_cities = city_summary.head(10)
    plt.subplot(2, 1, 1)
    plt.barh(top_cities['City'] + ', ' + top_cities['Country'], top_cities['Number of Top Investors'])
    plt.xlabel('Number of Top Investors')
    plt.title('Cities with the Most High-Impact Investors')
    plt.gca().invert_yaxis()

    # Visualization 2: Top investors and their primary cities
    plt.subplot(2, 1, 2)
    top_20_investors = city_df.head(20)
    #plt.figure(figsize=(14, 10))
    colors = plt.cm.Set3(range(len(top_20_investors)))

    bars = plt.barh(
        [f"{inv} ({city})" for inv, city in zip(top_20_investors['Investor'], top_20_investors['Primary City'])],
        top_20_investors['Investment Count'],
        color=colors
    )

    plt.xlabel('Number of Unicorn Investments')
    plt.title('Top 20 Most Active Investors and Their Primary Investment Cities')
    plt.gca().invert_yaxis()

    # Add value labels on bars
    for i, bar in enumerate(bars):
        width = bar.get_width()
        plt.text(width + 0.1, bar.get_y() + bar.get_height() / 2,
                 f'{int(width)}', ha='left', va='center')

    plt.tight_layout()
    plt.show()

    # Detailed breakdown of top 10 investors and their city focus
    print("\n" + "=" * 80)
    print("DETAILED BREAKDOWN: Top 10 Most Active Investors and Their Geographic Focus")
    print("=" * 80)

    for i, row in city_df.head(10).iterrows():
        print(f"\n{i + 1}. {row['Investor']}")
        print(f"   Total Investments: {row['Investment Count']}")
        print(f"   Primary Base: {row['Primary City']}, {row['Country']}")
        print(f"   Investment Cities: {row['All Cities']}")

    # Additional analysis: Show cities with the highest concentration of investor activity
    print("\n" + "=" * 80)
    print("INVESTOR HUB ANALYSIS: Cities with Strongest Investor Presence")
    print("=" * 80)

    # Calculate investor concentration score (investors × investments)
    city_summary['Hub Score'] = city_summary['Number of Top Investors'] * city_summary['Total Investments']
    hub_cities = city_summary.sort_values('Hub Score', ascending=False).head(10)

    for i, row in hub_cities.iterrows():
        print(f"{row['City'] + ', ' + row['Country']:<30} | "
              f"Investors: {row['Number of Top Investors']:<2} | "
              f"Investments: {row['Total Investments']:<3} | "
              f"Hub Score: {row['Hub Score']}")


    return investor_counts, top_investor_cities, city_data,



def extract_investors(investor_str):
    if pd.isna(investor_str):
        return []
    # Split by comma, but be careful with commas within investor names
    investors = []
    current = ""
    in_parentheses = 0

    for char in investor_str:
        if char == '(':
            in_parentheses += 1
        elif char == ')':
            in_parentheses -= 1

        if char == ',' and in_parentheses == 0:
            investors.append(current.strip())
            current = ""
        else:
            current += char

    if current.strip():
        investors.append(current.strip())

    return [inv.strip() for inv in investors if inv.strip()]


def run_complete_analysis():
    print("# Unicorn Companies Comprehensive Analysis")

    print("## Executive Summary")
    print(f"Total companies: {len(df)}")
    print(f"Total valuation: ${df['Valuation ($B)'].sum():.1f}B")
    print(f"Average valuation: ${df['Valuation ($B)'].mean():.2f}B")

    # ROI Analysis
    print("## ROI Leaders Analysis")
    roi_results = analyze_roi_leaders(df)

    # Speed Analysis
    print("## Speed to Unicorn Analysis")
    speed_results = analyze_speed_to_unicorn(df)

    # Geographic Analysis
    print("## Geographic Distribution Analysis")
    geo_results = analyze_geographic_distribution(df)

    # Investor Analysis
    print("## Investor Impact Analysis")
    investor_results = analyze_investor_impact(df)

    # Clustering Analysis - FIXED: Remove duplicate calls
    print("## Clustering Analysis")
    optimal_k = 3

    # Prepare data once
    X_scaled, X, financial_features = prepare_clustering_data(df)

    # Test K values and show plots
    k_range, wcss, X_scaled = test_different_k_values(X_scaled)
    elbow_method(k_range, wcss)
    siluette_method(X_scaled)

    # K-Means clustering
    cluster_summary, cluster_counts, df_clustered, cluster_labels = kmeans_algorithm(
        financial_features, X, X_scaled, optimal_k
    )

    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    # Visualizations
    kmeans_visualisation(X_scaled, cluster_labels, df_clustered, X_pca, pca)
    cluster_analysis(df_clustered, optimal_k)

    # K-Median (run only once)
    k_labels, centroids = k_median_manual(X, X_pca, df_clustered, optimal_k, X_scaled)
    compare_clustering_results(df_clustered, X_scaled, X_pca)

    # GMM clustering (run only once)
    df_gmm, gmm_model, X_scaled_gmm = gaussian_mixture_financial_clusters(df)

    # Valuation Prediction (run only once)
    print("## Valuation Prediction Analysis")
    prediction_results, best_model, final_predictions = predict_company_valuation(df)

    return {
        'roi_results': roi_results,
        'speed_results': speed_results,
        'geo_results': geo_results,
        'investor_results': investor_results,
        'prediction_results': prediction_results,
        'best_model': best_model,
        'final_predictions': final_predictions
    }
def prepare_clustering_data(df):
    financial_features = ['Valuation ($B)', 'Funding ($B)', 'ROI', 'Speed to Unicorn (years)']
    X = df[financial_features].copy()

    # Remove infinite values and NaN values
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna()

    # Standardize the data (crucial for K-Means)
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, X, financial_features

def test_different_k_values(X_scaled):
    # Test different K values
    wcss = []  # Within-Cluster Sum of Squares
    k_range = range(1, 11)  # Test K from 1 to 10

    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        wcss.append(kmeans.inertia_)
    return k_range, wcss, X_scaled

def elbow_method(k_range, wcss):
    plt.figure(figsize=(12, 6))
    plt.plot(k_range, wcss, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (K)', fontsize=12)
    plt.ylabel('WCSS (Within-Cluster Sum of Squares)', fontsize=12)
    plt.title('Elbow Method for Optimal Number of Clusters', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xticks(k_range)

    # Mark potential "elbow" point (usually K=3, 4 or 5)
    plt.axvline(x=3, color='red', linestyle='--', alpha=0.7, label='Suggested K=4')
    plt.legend()

    plt.tight_layout()
    plt.show()

def siluette_method(X_scaled):
    # Silhouette analysis for additional confirmation
    silhouette_scores = []

    for k in range(2, 11):  # Silhouette requires min 2 clusters
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        silhouette_avg = silhouette_score(X_scaled, cluster_labels)
        silhouette_scores.append(silhouette_avg)

    # Plot silhouette results
    plt.figure(figsize=(12, 6))
    plt.plot(range(2, 11), silhouette_scores, 'go-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (K)', fontsize=12)
    plt.ylabel('Average Silhouette Score', fontsize=12)
    plt.title('Silhouette Analysis for Optimal Number of Clusters', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.xticks(range(2, 11))

    plt.tight_layout()
    plt.show()

# Based on elbow and silhouette, choose optimal K

def kmeans_algorithm(financial_features, X, X_scaled, optimal_k):
    final_kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    cluster_labels = final_kmeans.fit_predict(X_scaled)

    # Add cluster labels to original DataFrame
    df_clustered = X.copy()
    df_clustered['Cluster'] = cluster_labels
    df_clustered['Company'] = df.loc[X.index, 'Company']
    df_clustered['Industry'] = df.loc[X.index, 'Industry']
    df_clustered['Country'] = df.loc[X.index, 'Country']

    print(f"Final clustering with K={optimal_k} completed!")
    print(f"Cluster distribution:\n{df_clustered['Cluster'].value_counts().sort_index()}")

    # Analyze characteristics of each cluster
    cluster_summary = df_clustered.groupby('Cluster')[financial_features].mean()
    cluster_counts = df_clustered['Cluster'].value_counts().sort_index()

    return cluster_summary, cluster_counts, df_clustered, cluster_labels


def kmeans_visualisation(X_scaled, cluster_labels, df_clustered, X_pca, pca):
    plt.figure(figsize=(12, 8))
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.7, s=50)
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel(f'PCA Component 1 ({pca.explained_variance_ratio_[0]:.1%} variance)', fontsize=12)
    plt.ylabel(f'PCA Component 2 ({pca.explained_variance_ratio_[1]:.1%} variance)', fontsize=12)
    plt.title('2D Cluster Visualization (PCA)', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)

    # Add some company labels for reference
    for i, (x, y) in enumerate(X_pca[:10]):  # Label first 10 companies
        plt.annotate(df_clustered.iloc[i]['Company'][:15], (x, y), xytext=(5, 5),
                     textcoords='offset points', fontsize=8, alpha=0.7)

    plt.tight_layout()
    plt.show()

def cluster_analysis(df_clustered,optimal_k):
    # Create cluster profiles based on characteristics
    cluster_profiles = {}

    # Enhanced cluster analysis based on visualization results
    for cluster_id in range(optimal_k):
        cluster_data = df_clustered[df_clustered['Cluster'] == cluster_id]

        # Calculate key metrics
        avg_valuation = cluster_data['Valuation ($B)'].mean()
        avg_funding = cluster_data['Funding ($B)'].mean()
        avg_roi = cluster_data['ROI'].mean()
        avg_speed = cluster_data['Speed to Unicorn (years)'].mean()

        # Calculate percentiles to understand relative positioning
        valuation_pct = (avg_valuation / df_clustered['Valuation ($B)'].mean()) * 100
        funding_pct = (avg_funding / df_clustered['Funding ($B)'].mean()) * 100
        roi_pct = (avg_roi / df_clustered['ROI'].mean()) * 100

        # Enhanced profile assignment based on cluster characteristics
        if cluster_id == 0:  # The small elite cluster (25 companies)
            if avg_valuation > 20 and avg_funding > 5:
                profile = "MEGA GIANTS"
            elif avg_valuation > 10:
                profile = "ELITE PERFORMERS"
            else:
                profile = "HIGH-VALUE CLUSTER"

        elif cluster_id == 1:  # The massive main cluster (1048 companies)
            if avg_valuation < 5 and avg_funding < 1:
                profile = "TYPICAL UNICORNS"
            elif avg_speed > 5:
                profile = "STANDARD GROWERS"
            else:
                profile = "MAIN STREAM"

        elif cluster_id == 2:  # The outlier (1 company)
            # Special handling for single-company cluster
            company_name = cluster_data['Company'].iloc[0]
            if avg_valuation > 50:
                profile = f"SUPER GIANT ({company_name})"
            elif avg_roi > 100:
                profile = f"ROI KING ({company_name})"
            else:
                profile = f"SPECIAL CASE ({company_name})"

        cluster_profiles[cluster_id] = {
            'profile_name': profile,
            'size': len(cluster_data),
            'avg_valuation': avg_valuation,
            'avg_funding': avg_funding,
            'avg_roi': avg_roi,
            'avg_speed': avg_speed,
            'valuation_vs_avg': f"{valuation_pct:.0f}%",
            'funding_vs_avg': f"{funding_pct:.0f}%"
        }

    print("\n" + "=" * 80)
    print("CLUSTER ANALYSIS")
    print("=" * 80)

    for cluster_id, profile_data in cluster_profiles.items():
        print(f"\nCLUSTER {cluster_id}: {profile_data['profile_name']}")
        print(f"   Size: {profile_data['size']} companies")
        print(f"   Avg Valuation: ${profile_data['avg_valuation']:.2f}B ({profile_data['valuation_vs_avg']} of average)")
        print(f"   Avg Funding: ${profile_data['avg_funding']:.2f}B ({profile_data['funding_vs_avg']} of average)")
        print(f"   Avg ROI: {profile_data['avg_roi']:.1f}x")
        print(f"   Avg Speed to Unicorn: {profile_data['avg_speed']:.1f} years")

        # Show top industries in this cluster
        cluster_companies = df_clustered[df_clustered['Cluster'] == cluster_id]
        top_industries = cluster_companies['Industry'].value_counts().head(3)
        print(f"   Top Industries: {', '.join([f'{ind} ({count})' for ind, count in top_industries.items()])}")

        # Show representative companies
        if profile_data['size'] <= 5:
            # Show all companies for small clusters
            companies = cluster_companies['Company'].tolist()
            print(f"   Companies: {', '.join(companies)}")
        else:
            # Show sample for larger clusters
            sample_companies = cluster_companies['Company'].head(3).tolist()
            print(f"   Sample Companies: {', '.join(sample_companies)}...")

    # Special analysis for the outlier cluster
    if cluster_profiles[2]['size'] == 1:
        outlier_company = df_clustered[df_clustered['Cluster'] == 2]['Company'].iloc[0]
        outlier_data = df_clustered[df_clustered['Cluster'] == 2].iloc[0]

        print(f"\nOUTLIER ANALYSIS: {outlier_company}")
        print(f"   Why it's an outlier:")
        print(f"   • Valuation: ${outlier_data['Valuation ($B)']:.1f}B")
        print(f"   • Funding: ${outlier_data['Funding ($B)']:.1f}B")
        print(f"   • ROI: {outlier_data['ROI']:.1f}x")
        print(f"   • Speed: {outlier_data['Speed to Unicorn (years)']:.1f} years")
        print(f"   • Industry: {outlier_data['Industry']}")

def k_median_manual(X, X_pca, df_clustered, optimal_k, X_scaled, max_iters=100, random_state=42):
    import numpy as np
    from sklearn.metrics.pairwise import manhattan_distances

    # Convert to numpy array if it's a DataFrame
    if hasattr(X, 'values'):
        X_array = X.values
    else:
        X_array = X

    np.random.seed(random_state)

    # Initialize random centroids from the actual data points
    n_samples, n_features = X_array.shape
    random_indices = np.random.choice(n_samples, optimal_k, replace=False)
    centroids = X_array[random_indices]

    print(f"K-Median clustering with K={optimal_k}")
    print(f"Initial centroids from indices: {random_indices}")

    for iteration in range(max_iters):
        # Assign clusters based on Manhattan distance
        distances = manhattan_distances(X_array, centroids)
        labels = np.argmin(distances, axis=1)

        # Update centroids as medians (not means)
        new_centroids = np.zeros_like(centroids)
        for i in range(optimal_k):
            cluster_points = X_array[labels == i]
            if len(cluster_points) > 0:
                new_centroids[i] = np.median(cluster_points, axis=0)
            else:
                new_centroids[i] = centroids[i]  # Keep old centroid if cluster is empty

        # Check for convergence
        if np.allclose(centroids, new_centroids):
            print(f"K-Median converged after {iteration + 1} iterations")
            break

        centroids = new_centroids

    # Add K-Median labels to dataframe
    df_clustered['KMedian_Cluster'] = labels

    return labels, centroids


def compare_clustering_results(df_clustered, X_scaled, X_pca):
    from sklearn.metrics import silhouette_score, adjusted_rand_score

    print("\n" + "=" * 60)
    print("K-MEANS vs K-MEDIAN COMPARISON")
    print("=" * 60)

    # Cluster distributions
    kmeans_dist = df_clustered['Cluster'].value_counts().sort_index()
    kmedian_dist = df_clustered['KMedian_Cluster'].value_counts().sort_index()

    print(f"\nCLUSTER DISTRIBUTIONS:")
    print(f"K-Means:  {kmeans_dist.tolist()}")
    print(f"K-Median: {kmedian_dist.tolist()}")

    # Silhouette scores
    kmeans_silhouette = silhouette_score(X_scaled, df_clustered['Cluster'])
    kmedian_silhouette = silhouette_score(X_scaled, df_clustered['KMedian_Cluster'])

    print(f"\nSILHOUETTE SCORES:")
    print(f"K-Means:  {kmeans_silhouette:.4f}")
    print(f"K-Median: {kmedian_silhouette:.4f}")

    # Cluster similarity
    ari_score = adjusted_rand_score(df_clustered['Cluster'], df_clustered['KMedian_Cluster'])
    print(f"Adjusted Rand Index (similarity): {ari_score:.4f}")

    # Analyze K-Median clusters
    analyze_kmedian_clusters(df_clustered)

    # Visualize comparison
    visualize_clustering_comparison(df_clustered, X_pca)


def analyze_kmedian_clusters(df_clustered):
    print("\n" + "=" * 50)
    print("K-MEDIAN CLUSTER PROFILES")
    print("=" * 50)

    financial_features = ['Valuation ($B)', 'Funding ($B)', 'ROI', 'Speed to Unicorn (years)']

    for cluster_id in sorted(df_clustered['KMedian_Cluster'].unique()):
        cluster_data = df_clustered[df_clustered['KMedian_Cluster'] == cluster_id]

        # Calculate metrics
        metrics = {}
        for feature in financial_features:
            metrics[feature] = cluster_data[feature].mean()

        # Determine cluster profile
        avg_val = metrics['Valuation ($B)']
        avg_funding = metrics['Funding ($B)']
        avg_roi = metrics['ROI']
        avg_speed = metrics['Speed to Unicorn (years)']

        if avg_val > 20:
            profile = "HIGH-VALUE GIANTS"
        elif avg_roi > 50:
            profile = "HIGH-ROI STARS"
        elif avg_speed < 3:
            profile = "FAST RISERS"
        elif avg_funding < 0.5:
            profile = "LEAN PERFORMERS"
        else:
            profile = "BALANCED UNICORNS"

        print(f"\nK-MEDIAN CLUSTER {cluster_id}: {profile}")
        print(f"   Size: {len(cluster_data)} companies")
        print(f"   Valuation: ${avg_val:.2f}B")
        print(f"   Funding: ${avg_funding:.2f}B")
        print(f"   ROI: {avg_roi:.1f}x")
        print(f"   Speed: {avg_speed:.1f} years")

        # Top industries
        top_industries = cluster_data['Industry'].value_counts().head(2)
        print(f"   Top Industries: {', '.join(top_industries.index)}")


def visualize_clustering_comparison(df_clustered, X_pca):

    plt.figure(figsize=(12, 5))

    # K-Means results
    plt.subplot(1, 2, 1)
    scatter1 = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df_clustered['Cluster'], cmap='viridis', alpha=0.7, s=30)
    plt.colorbar(scatter1, label='Cluster')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.title('K-Means Clustering')

    # K-Median results
    plt.subplot(1, 2, 2)
    scatter2 = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df_clustered['KMedian_Cluster'], cmap='plasma', alpha=0.7, s=30)
    plt.colorbar(scatter2, label='Cluster')
    plt.xlabel('PCA Component 1')
    plt.ylabel('PCA Component 2')
    plt.title('K-Median Clustering')

    plt.tight_layout()
    plt.show()


def gaussian_mixture_financial_clusters(df):
    """
    Gaussian Mixture Model clustering for financial performance
    """
    print("\n" + "=" * 80)
    print("GAUSSIAN MIXTURE MODEL - FINANCIAL PERFORMANCE CLUSTERS")
    print("=" * 80)

    # Data preparation
    financial_features = ['Valuation ($B)', 'Funding ($B)', 'ROI', 'Speed to Unicorn (years)']
    X = df[financial_features].copy()

    # Data cleaning
    X = X.replace([np.inf, -np.inf], np.nan)
    X = X.dropna()

    # Standardization
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    # Determining optimal number of components
    n_components_range = range(2, 8)
    aic_scores = []
    bic_scores = []
    silhouette_scores = []

    for n_components in n_components_range:
        gmm = GaussianMixture(n_components=n_components, random_state=42, covariance_type='full')
        cluster_labels = gmm.fit_predict(X_scaled)

        aic_scores.append(gmm.aic(X_scaled))
        bic_scores.append(gmm.bic(X_scaled))
        silhouette_scores.append(silhouette_score(X_scaled, cluster_labels))

    # Visualization of AIC and BIC criteria
    plt.figure(figsize=(15, 5))

    plt.subplot(1, 3, 1)
    plt.plot(n_components_range, aic_scores, 'bo-', label='AIC')
    plt.xlabel('Number of Components')
    plt.ylabel('AIC Score')
    plt.title('AIC Criterion')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 2)
    plt.plot(n_components_range, bic_scores, 'ro-', label='BIC')
    plt.xlabel('Number of Components')
    plt.ylabel('BIC Score')
    plt.title('BIC Criterion')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 3, 3)
    plt.plot(n_components_range, silhouette_scores, 'go-', label='Silhouette')
    plt.xlabel('Number of Components')
    plt.ylabel('Silhouette Score')
    plt.title('Silhouette Analysis')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()

    # Selection of optimal number of components
    optimal_components = 4  # Based on profile analysis

    # Final GMM model
    final_gmm = GaussianMixture(n_components=optimal_components, random_state=42, covariance_type='full')
    gmm_labels = final_gmm.fit_predict(X_scaled)
    probabilities = final_gmm.predict_proba(X_scaled)

    # Adding clusters to DataFrame
    df_gmm = X.copy()
    df_gmm['GMM_Cluster'] = gmm_labels
    df_gmm['Company'] = df.loc[X.index, 'Company']
    df_gmm['Industry'] = df.loc[X.index, 'Industry']
    df_gmm['Country'] = df.loc[X.index, 'Country']
    df_gmm['Max_Probability'] = np.max(probabilities, axis=1)

    # Cluster analysis
    analyze_gmm_clusters(df_gmm, financial_features, probabilities)

    # Visualization
    visualize_gmm_results(df_gmm, X_scaled, financial_features)

    # Detailed profile analysis
    detailed_cluster_profiles(df_gmm, financial_features)

    return df_gmm, final_gmm, X_scaled


def analyze_gmm_clusters(df_gmm, features, probabilities):
    """
    Detailed analysis of GMM clusters
    """
    print(f"\nGMM CLUSTERS - DISTRIBUTION:")
    cluster_dist = df_gmm['GMM_Cluster'].value_counts().sort_index()

    for cluster_id, count in cluster_dist.items():
        avg_prob = df_gmm[df_gmm['GMM_Cluster'] == cluster_id]['Max_Probability'].mean()
        print(f"Cluster {cluster_id}: {count:>3} companies (average probability: {avg_prob:.3f})")

    # Cluster characteristics
    print(f"\nAVERAGE VALUES BY CLUSTER:")
    cluster_means = df_gmm.groupby('GMM_Cluster')[features].mean()

    # Formatted display
    print(f"{'Cluster':<8} {'Valuation':<12} {'Funding':<12} {'ROI':<10} {'Speed':<10}")
    print("-" * 55)

    for cluster_id in sorted(df_gmm['GMM_Cluster'].unique()):
        means = cluster_means.loc[cluster_id]
        print(f"{cluster_id:<8} ${means['Valuation ($B)']:<11.2f}B ${means['Funding ($B)']:<11.2f}B "
              f"{means['ROI']:<9.1f}x {means['Speed to Unicorn (years)']:<9.1f}")


def visualize_gmm_results(df_gmm, X_scaled, features):
    """
    Visualization of GMM results
    """
    # PCA for visualization
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X_scaled)

    plt.figure(figsize=(15, 5))

    # 1. PCA visualization with clusters
    plt.subplot(1, 3, 1)
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=df_gmm['GMM_Cluster'],cmap='Set2', alpha=0.7, s=50)
    plt.colorbar(scatter, label='Cluster')
    plt.xlabel(f'PCA 1 ({pca.explained_variance_ratio_[0]:.1%})')
    plt.ylabel(f'PCA 2 ({pca.explained_variance_ratio_[1]:.1%})')
    plt.title('GMM Clusters - PCA Visualization')
    plt.grid(True, alpha=0.3)

    # 2. Probability distribution
    plt.subplot(1, 3, 2)
    plt.hist(df_gmm['Max_Probability'], bins=20, alpha=0.7, color='skyblue', edgecolor='black')
    plt.xlabel('Maximum Membership Probability')
    plt.ylabel('Number of Companies')
    plt.title('Membership Probability Distribution')
    plt.grid(True, alpha=0.3)

    # 3. Heatmap of average values by cluster
    plt.subplot(1, 3, 3)
    cluster_means = df_gmm.groupby('GMM_Cluster')[features].mean()

    # Normalization for better visualization
    normalized_means = (cluster_means - cluster_means.mean()) / cluster_means.std()

    sns.heatmap(normalized_means.T, annot=True, cmap='RdYlBu', center=0,
                fmt='.2f', cbar_kws={'label': 'Standardized Values'})
    plt.title('Average Values by Cluster\n(standardized)')

    plt.tight_layout()
    plt.show()


def detailed_cluster_profiles(df_gmm, features):
    """
    Detailed profiles of each cluster according to defined categories
    """
    print("\n" + "=" * 80)
    print("DETAILED FINANCIAL CLUSTER PROFILES")
    print("=" * 80)

    cluster_profiles = {}

    for cluster_id in sorted(df_gmm['GMM_Cluster'].unique()):
        cluster_data = df_gmm[df_gmm['GMM_Cluster'] == cluster_id]

        # Basic metrics
        avg_valuation = cluster_data['Valuation ($B)'].mean()
        avg_funding = cluster_data['Funding ($B)'].mean()
        avg_roi = cluster_data['ROI'].mean()
        avg_speed = cluster_data['Speed to Unicorn (years)'].mean()

        # Profile determination
        profile = determine_financial_profile(avg_valuation, avg_funding, avg_roi, avg_speed)

        cluster_profiles[cluster_id] = {
            'profile_name': profile,
            'size': len(cluster_data),
            'avg_valuation': avg_valuation,
            'avg_funding': avg_funding,
            'avg_roi': avg_roi,
            'avg_speed': avg_speed,
            'valuation_rank': '',
            'funding_rank': '',
            'roi_rank': '',
            'speed_rank': ''
        }

    # Ranking within clusters
    for metric in ['avg_valuation', 'avg_funding', 'avg_roi', 'avg_speed']:
        values = [profile[metric] for profile in cluster_profiles.values()]
        ranks = sorted(range(len(values)), key=lambda i: values[i], reverse=True)

        for i, cluster_id in enumerate(cluster_profiles.keys()):
            rank = ranks.index(i) + 1
            rank_suffix = {1: ' (HIGHEST)', 2: ' (HIGH)', 3: ' (MEDIUM)', 4: ' (LOW)'}
            cluster_profiles[cluster_id][metric.replace('avg_', '') + '_rank'] = f"{rank}{rank_suffix.get(rank, '')}"

    # Display detailed profiles
    for cluster_id, profile in cluster_profiles.items():
        print(f"\nCLUSTER {cluster_id}: {profile['profile_name']}")
        print(f"   Size: {profile['size']} companies")
        print(f"   Valuation: ${profile['avg_valuation']:.2f}B {profile['valuation_rank']}")
        print(f"   Funding: ${profile['avg_funding']:.2f}B {profile['funding_rank']}")
        print(f"   ROI: {profile['avg_roi']:.1f}x {profile['roi_rank']}")
        print(f"   Speed: {profile['avg_speed']:.1f} years {profile['speed_rank']}")

        # Top industries
        cluster_companies = df_gmm[df_gmm['GMM_Cluster'] == cluster_id]
        top_industries = cluster_companies['Industry'].value_counts().head(3)
        print(f"   Top industries: {', '.join([f'{ind} ({count})' for ind, count in top_industries.items()])}")

        # Representative companies (highest membership probability)
        representative = cluster_companies.nlargest(3, 'Max_Probability')[['Company', 'Max_Probability']]
        print(f"   Representative companies:")
        for _, company in representative.iterrows():
            print(f"      • {company['Company']} (probability: {company['Max_Probability']:.3f})")


def determine_financial_profile(valuation, funding, roi, speed):
    """
    Determines financial profile based on cluster characteristics
    """
    # Define thresholds
    HIGH_ROI_THRESHOLD = 50  # x return
    LOW_FUNDING_THRESHOLD = 0.5  # $B
    HIGH_FUNDING_THRESHOLD = 2.0  # $B
    FAST_SPEED_THRESHOLD = 4.0  # years
    HIGH_VALUATION_THRESHOLD = 8.0  # $B

    if roi > HIGH_ROI_THRESHOLD and funding < LOW_FUNDING_THRESHOLD:
        return "HIGH ROI, LOW FUNDING - Efficient performers"
    elif funding > HIGH_FUNDING_THRESHOLD and valuation > HIGH_VALUATION_THRESHOLD:
        return "WELL-FUNDED GIANTS - Well-funded giants"
    elif speed > FAST_SPEED_THRESHOLD and roi < HIGH_ROI_THRESHOLD:
        return "SLOW BUT STEADY - Slow but steady"
    elif speed <= FAST_SPEED_THRESHOLD and valuation > HIGH_VALUATION_THRESHOLD / 2:
        return "FAST RISERS - Fast risers"
    elif funding < LOW_FUNDING_THRESHOLD and speed <= FAST_SPEED_THRESHOLD:
        return "LEAN GROWTH - Lean growth"
    else:
        return "BALANCED PERFORMERS - Balanced performers"


def predict_company_valuation(df):
    """
    Predict valuation of unicorn companies using multiple regression models
    """
    print("\n" + "=" * 80)
    print("PREDVIĐANJE VREDNOSTI UNICORN KOMPANIJA - REGRESIONA ANALIZA")
    print("=" * 80)

    # Priprema podataka za model
    df_model = df.copy()

    # Feature engineering
    df_model = create_features_for_prediction(df_model)

    # Odabir feature-a za model (samo one koji postoje)
    possible_features = [
        'Funding ($B)', 'ROI', 'Speed to Unicorn (years)', 'Year Founded',
        'Year Joined', 'Funding_to_Valuation_Ratio', 'Log_Funding',
        'Industry_Encoded', 'Country_Encoded', 'Continent_Encoded',
        'Company_Age', 'Years_as_Unicorn'
    ]

    # Odaberi samo feature-e koji postoje u DataFrame-u
    feature_columns = [f for f in possible_features if f in df_model.columns]

    # Target variable
    target_column = 'Valuation ($B)'

    # Proveri da li target kolona postoji
    if target_column not in df_model.columns:
        print("GREŠKA: Target kolona 'Valuation ($B)' ne postoji u datasetu!")
        return {}, None, None

    # Uklanjanje redova sa nedostajućim vrednostima
    model_data = df_model[feature_columns + [target_column]].dropna()

    if len(model_data) == 0:
        print("GREŠKA: Nema podataka za model nakon uklanjanja NaN vrednosti!")
        return {}, None, None

    X = model_data[feature_columns]
    y = model_data[target_column]

    print(f"Podaci za model: {len(X)} kompanija")
    print(f"Broj feature-a: {len(feature_columns)}")
    print(f"Prosečna vrednost: ${y.mean():.2f}B")
    print(f"Korišćeni feature-i: {', '.join(feature_columns)}")

    # Podela na train i test set
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Definicija modela
    models = {
        'Linear Regression': LinearRegression(),
        'Ridge Regression': Ridge(alpha=1.0),
        'Lasso Regression': Lasso(alpha=0.1),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42),
        'XGBoost': xgb.XGBRegressor(n_estimators=100, random_state=42),
        'SVR': SVR(kernel='rbf', C=1.0)
    }

    # Evaluacija modela
    results = {}
    best_model = None
    best_score = -np.inf

    print("\nEVALUACIJA MODELA:")
    print("-" * 60)
    print(f"{'Model':<20} {'R² Score':<10} {'MAE':<10} {'RMSE':<10}")
    print("-" * 60)

    for name, model in models.items():
        try:
            # Treniranje modela
            model.fit(X_train, y_train)

            # Predikcije
            y_pred = model.predict(X_test)

            # Metrike
            r2 = r2_score(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = np.sqrt(mean_squared_error(y_test, y_pred))

            results[name] = {
                'model': model,
                'r2': r2,
                'mae': mae,
                'rmse': rmse,
                'predictions': y_pred
            }

            print(f"{name:<20} {r2:<10.4f} ${mae:<9.2f}B ${rmse:<9.2f}B")

            # Čuvanje najboljeg modela
            if r2 > best_score:
                best_score = r2
                best_model = name
        except Exception as e:
            print(f"{name:<20} ERROR: {str(e)}")

    if not results:
        print("Nijedan model nije uspešno treniran!")
        return {}, None, None

    print("-" * 60)
    print(f"NAJBOLJI MODEL: {best_model} (R² = {best_score:.4f})")

    # Cross-validacija za najbolji model
    best_model_instance = results[best_model]['model']
    print(f"\nDETALJNA VALIDACIJA ZA {best_model}:")
    cv_results = improved_cross_validation(X, y, best_model_instance, best_model)
    #cv_scores = cross_val_score(best_model_instance, X, y, cv=5, scoring='r2')
    #print(f"Cross-validation R²: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

    # Vizuelizacija rezultata
    visualize_prediction_results(results, best_model, X_test, y_test)

    # Analiza feature importance
    if hasattr(best_model_instance, 'feature_importances_'):
        analyze_feature_importance(best_model_instance, feature_columns, X)

    # Predikcije za celu bazu podataka
    final_predictions = make_final_predictions(df_model, best_model_instance, feature_columns, target_column)

    return results, best_model_instance, final_predictions


def improved_cross_validation(X, y, best_model, model_name):
    """
    Poboljšana cross-validacija sa više metrika
    """
    from sklearn.model_selection import cross_validate

    scoring = {
        'r2': 'r2',
        'mae': 'neg_mean_absolute_error',
        'rmse': 'neg_root_mean_squared_error'
    }

    cv_results = cross_validate(best_model, X, y, cv=5, scoring=scoring)

    print(f"\nDETALJNA CROSS-VALIDACIJA ZA {model_name}:")
    print(f"R²: {cv_results['test_r2'].mean():.4f} (+/- {cv_results['test_r2'].std() * 2:.4f})")
    print(f"MAE: ${-cv_results['test_mae'].mean():.2f}B (+/- ${cv_results['test_mae'].std() * 2:.2f}B)")
    print(f"RMSE: ${-cv_results['test_rmse'].mean():.2f}B (+/- ${cv_results['test_rmse'].std() * 2:.2f}B)")

    return cv_results


def create_features_for_prediction(df):
    """
    Kreiraj dodatne feature-e za bolju predikciju
    """
    df_featured = df.copy()

    # Osnovni feature-i
    df_featured['Funding_to_Valuation_Ratio'] = df_featured['Funding ($B)'] / df_featured['Valuation ($B)']
    df_featured['Log_Funding'] = np.log1p(df_featured['Funding ($B)'])
    df_featured['Log_Valuation'] = np.log1p(df_featured['Valuation ($B)'])

    # Enkodiranje kategorijskih promenljivih
    categorical_columns = ['Industry', 'Country', 'Continent']
    for col in categorical_columns:
        if col in df_featured.columns:
            # Popuni nedostajuće vrednosti pre enkodiranja
            df_featured[col] = df_featured[col].fillna('Unknown')
            try:
                le = LabelEncoder()
                df_featured[f'{col}_Encoded'] = le.fit_transform(df_featured[col])
            except Exception as e:
                print(f"Greška pri enkodiranju {col}: {e}")
                df_featured[f'{col}_Encoded'] = 0

    # Vremenski feature-i - proveri da li kolone postoje
    if 'Year Founded' in df_featured.columns:
        df_featured['Year Founded'] = pd.to_numeric(df_featured['Year Founded'], errors='coerce')
        df_featured['Company_Age'] = 2024 - df_featured['Year Founded']

    if 'Year Joined' in df_featured.columns:
        df_featured['Year Joined'] = pd.to_numeric(df_featured['Year Joined'], errors='coerce')
        df_featured['Years_as_Unicorn'] = 2024 - df_featured['Year Joined']

    # Zamena beskonačnih vrednosti i NaN vrednosti
    df_featured = df_featured.replace([np.inf, -np.inf], np.nan)

    # Popuni nedostajuće vrednosti za numeričke kolone
    numeric_columns = df_featured.select_dtypes(include=[np.number]).columns
    df_featured[numeric_columns] = df_featured[numeric_columns].fillna(0)

    return df_featured


def visualize_prediction_results(results, best_model_name, X_test, y_test):
    """
    Vizuelizacija rezultata predikcije
    """
    best_result = results[best_model_name]
    y_pred = best_result['predictions']

    plt.figure(figsize=(15, 5))

    # 1. Stvarna vs Predviđena vrednost
    plt.subplot(1, 3, 1)
    plt.scatter(y_test, y_pred, alpha=0.6, color='blue')
    plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], 'r--', lw=2)
    plt.xlabel('Stvarna Vrednost ($B)')
    plt.ylabel('Predviđena Vrednost ($B)')
    plt.title(f'{best_model_name}\nStvarna vs Predviđena Vrednost')
    plt.grid(True, alpha=0.3)

    # Dodaj R² score na graf
    r2 = best_result['r2']
    plt.text(0.05, 0.95, f'R² = {r2:.4f}', transform=plt.gca().transAxes,
             bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.8))

    # 2. Reziduali
    plt.subplot(1, 3, 2)
    residuals = y_test - y_pred
    plt.scatter(y_pred, residuals, alpha=0.6, color='green')
    plt.axhline(y=0, color='red', linestyle='--')
    plt.xlabel('Predviđena Vrednost ($B)')
    plt.ylabel('Reziduali')
    plt.title('Analiza Reziduala')
    plt.grid(True, alpha=0.3)

    # 3. Poređenje performansi modela
    plt.subplot(1, 3, 3)
    model_names = list(results.keys())
    r2_scores = [results[name]['r2'] for name in model_names]

    bars = plt.barh(model_names, r2_scores, color='skyblue')
    plt.xlabel('R² Score')
    plt.title('Poređenje Performansi Modela')
    plt.xlim(0, 1)

    # Dodaj vrednosti na bar plot
    for bar, score in zip(bars, r2_scores):
        plt.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2,
                 f'{score:.4f}', va='center', fontsize=9)

    plt.tight_layout()
    plt.show()

    # Prikaz grešaka po modelima
    print("\nDETALJNA ANALIZA GREŠAKA:")
    print("-" * 70)
    print(f"{'Model':<20} {'MAE ($B)':<12} {'RMSE ($B)':<12} {'R²':<10} {'Max Error ($B)':<15}")
    print("-" * 70)

    for name, result in results.items():
        y_pred = result['predictions']
        max_error = np.max(np.abs(y_test - y_pred))
        print(f"{name:<20} ${result['mae']:<11.2f} ${result['rmse']:<11.2f} {result['r2']:<10.4f} ${max_error:<14.2f}")


def analyze_feature_importance(model, feature_names, X):
    """
    Analiza značaja feature-a za tree-based modele
    """
    if hasattr(model, 'feature_importances_'):
        print("\nANALIZA ZNAČAJA FEATURE-A:")
        print("-" * 50)

        importances = model.feature_importances_
        indices = np.argsort(importances)[::-1]

        # Prikaz top 10 najznačajnijih feature-a
        print("Top 10 najznačajnijih feature-a:")
        for i in range(min(10, len(feature_names))):
            print(f"{i + 1:2d}. {feature_names[indices[i]]:<30} {importances[indices[i]]:.4f}")

        # Vizuelizacija feature importance
        plt.figure(figsize=(10, 6))
        top_features = min(10, len(feature_names))
        plt.barh(range(top_features), importances[indices[:top_features]][::-1])
        plt.yticks(range(top_features), [feature_names[i] for i in indices[:top_features]][::-1])
        plt.xlabel('Značaj Feature-a')
        plt.title('10 Najznačajnijih Feature-a za Predikciju Vrednosti')
        plt.tight_layout()
        plt.show()


def make_final_predictions(df, best_model, feature_columns, target_column):
    """
    Konačne predikcije za sve kompanije
    """
    # Priprema podataka
    model_data = df[feature_columns + [target_column]].dropna()
    X_full = model_data[feature_columns]
    y_full = model_data[target_column]

    # Ponovno treniranje na celom datasetu
    best_model.fit(X_full, y_full)

    # Predikcije za sve kompanije
    final_predictions = best_model.predict(X_full)

    # Kreiranje DataFrame sa rezultatima
    results_df = df.loc[model_data.index].copy()
    results_df['Predicted_Valuation ($B)'] = final_predictions
    results_df['Prediction_Error ($B)'] = results_df['Valuation ($B)'] - results_df['Predicted_Valuation ($B)']
    results_df['Prediction_Error_Pct'] = (results_df['Prediction_Error ($B)'] / results_df['Valuation ($B)']) * 100

    # Analiza najboljih i najgorih predikcija
    analyze_prediction_quality(results_df)

    return results_df


def analyze_prediction_quality(results_df):
    """
    Analiza kvaliteta predikcija
    """
    print("\n" + "=" * 80)
    print("ANALIZA KVALITETA PREDIKCIJA")
    print("=" * 80)

    # Osnovne statistike greške
    avg_error = results_df['Prediction_Error ($B)'].mean()
    avg_abs_error = results_df['Prediction_Error ($B)'].abs().mean()
    avg_pct_error = results_df['Prediction_Error_Pct'].abs().mean()

    print(f"Prosečna greška: ${avg_error:.2f}B")
    print(f"Prosečna apsolutna greška: ${avg_abs_error:.2f}B")
    print(f"Prosečna procentualna greška: {avg_pct_error:.2f}%")

    # Najtačnije predikcije (top 10) - ISPRAVLJENO
    print("\nNAJTAČNIJE PREDIKCIJE (top 10):")
    print("-" * 80)

    # Kreiraj privremenu kolonu za apsolutnu vrednost greške
    results_df_temp = results_df.copy()
    results_df_temp['Abs_Prediction_Error_Pct'] = results_df_temp['Prediction_Error_Pct'].abs()
    accurate_predictions = results_df_temp.nsmallest(10, 'Abs_Prediction_Error_Pct')[
        ['Company', 'Industry', 'Valuation ($B)', 'Predicted_Valuation ($B)', 'Prediction_Error_Pct']
    ]

    for _, row in accurate_predictions.iterrows():
        print(f"{row['Company']:<25} | Stvarno: ${row['Valuation ($B)']:.1f}B | "
              f"Predviđeno: ${row['Predicted_Valuation ($B)']:.1f}B | "
              f"Greška: {row['Prediction_Error_Pct']:.1f}%")

    # Najveće greške (top 10) - ISPRAVLJENO
    print("\nNAJVEĆE GREŠKE (top 10):")
    print("-" * 80)

    largest_errors = results_df_temp.nlargest(10, 'Abs_Prediction_Error_Pct')[
        ['Company', 'Industry', 'Valuation ($B)', 'Predicted_Valuation ($B)', 'Prediction_Error_Pct']
    ]

    for _, row in largest_errors.iterrows():
        print(f"{row['Company']:<25} | Stvarno: ${row['Valuation ($B)']:.1f}B | "
              f"Predviđeno: ${row['Predicted_Valuation ($B)']:.1f}B | "
              f"Greška: {row['Prediction_Error_Pct']:.1f}%")

    # Očisti privremenu kolonu
    del results_df_temp

    # Vizuelizacija distribucije grešaka
    plt.figure(figsize=(12, 4))

    plt.subplot(1, 2, 1)
    plt.hist(results_df['Prediction_Error_Pct'], bins=50, alpha=0.7, color='lightcoral', edgecolor='black')
    plt.xlabel('Procentualna Greška Predikcije (%)')
    plt.ylabel('Broj Kompanija')
    plt.title('Distribucija Grešaka Predikcije')
    plt.grid(True, alpha=0.3)

    plt.subplot(1, 2, 2)
    plt.scatter(results_df['Valuation ($B)'], results_df['Prediction_Error_Pct'], alpha=0.6)
    plt.xlabel('Stvarna Vrednost ($B)')
    plt.ylabel('Procentualna Greška (%)')
    plt.title('Odnos Vrednosti i Greške Predikcije')
    plt.axhline(y=0, color='red', linestyle='--', alpha=0.7)
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.show()