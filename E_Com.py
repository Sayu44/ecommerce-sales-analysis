import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv('data.csv',encoding ='latin-1')
df.head()
df.shape
df.info()
df.isnull().sum()
# Drop rows with missing CustomerID
df.dropna(subset=['CustomerID'],inplace=True)
print(df)
# Remove cancelled orders (InvoiceNo starting with 'C')
df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]

# Remove negative or zero quantities and prices
df = df[df['Quantity']>0]
df = df[df['UnitPrice']>0]
print(df)

# Create a TotalPrice column
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
print(df)


# Convert InvoiceDate to datetime
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])   
print(df)

# Extract useful time columns
df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])

# Extract useful time columns
df['Month'] = df['InvoiceDate'].dt.month

df['Hour'] = df['InvoiceDate'].dt.hour
df['DayOfWeek'] = df['InvoiceDate'].dt.day_name()

print("Clean data shape:", df.shape)

#Q.Which months have the highest sales?
monthly_sales = df.groupby('Month')['TotalPrice'].sum()

plt.figure(figsize=(10,5))
monthly_sales.plot(kind='bar', color='steelblue')
plt.title('Monthly Revenue')
plt.xlabel('Month')
plt.ylabel('Total Revenue')
plt.xticks(ticks=range(12),
           labels=['Jan','Feb','Mar','Apr','May','Jun',
                   'Jul','Aug','Sep','Oct','Nov','Dec'],
           rotation=45)
plt.tight_layout()
plt.savefig('monthly_revenue.png', bbox_inches='tight', dpi=150)
plt.show()

#Q.Top 10 countries by revenue?
top_countries = df.groupby('Country')['TotalPrice'].sum()\
                  .sort_values(ascending=False).head(10)

plt.figure(figsize=(10,5))
top_countries.plot(kind='barh', color='coral')
plt.title('Top 10 Countries by Revenue')
plt.xlabel('Total Revenue')
plt.tight_layout()
plt.savefig('top_countries.png', bbox_inches='tight', dpi=150)
plt.show()

#Q.Top 10 best-selling products?
products = df.groupby('Description')['Quantity'].sum()
products = products.sort_values(ascending=False)
top_products = products.head(10)

print(top_products)

plt.figure(figsize=(10,5))
top_products.plot(kind='barh', color='mediumseagreen')
plt.title('Top 10 Best-Selling Products')
plt.xlabel('Total Quantity Sold')
plt.tight_layout()
plt.savefig('top_products.png', bbox_inches='tight', dpi=150)
plt.show()

#Q.What hour do most orders happen?
hourly_orders = df.groupby('Hour')['InvoiceNo'].nunique()

plt.figure(figsize=(10,5))
hourly_orders.plot(kind='line', marker='o', color='purple')
plt.title('Orders by Hour of Day')
plt.xlabel('Hour')
plt.ylabel('Number of Orders')
plt.tight_layout()
plt.savefig('hourly_orders.png', bbox_inches='tight', dpi=150)
plt.show()

#RFM Customer Analysis
import datetime as dt

# Set reference date
snapshot_date = df['InvoiceDate'].max() + dt.timedelta(days=1)

# Calculate RFM
rfm = df.groupby('CustomerID').agg({
    'InvoiceDate'  : lambda x: (snapshot_date - x.max()).days,  # Recency
    'InvoiceNo'    : 'nunique',                                  # Frequency
    'TotalPrice'   : 'sum'                                       # Monetary
}).reset_index()

rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

# Score each customer 1-4
rfm['R_Score'] = pd.qcut(rfm['Recency'],   4, labels=[4,3,2,1])
rfm['F_Score'] = pd.qcut(rfm['Frequency'].rank(method='first'), 4, labels=[1,2,3,4])
rfm['M_Score'] = pd.qcut(rfm['Monetary'],  4, labels=[1,2,3,4])

# Combine into RFM score
rfm['RFM_Score'] = rfm['R_Score'].astype(str) + \
                   rfm['F_Score'].astype(str) + \
                   rfm['M_Score'].astype(str)

# Label customer segments
def segment(row):
    score = int(row['R_Score']) + int(row['F_Score']) + int(row['M_Score'])
    if score >= 10: return 'Champion'
    elif score >= 7: return 'Loyal'
    elif score >= 5: return 'At Risk'
    else: return 'Lost'

rfm['Segment'] = rfm.apply(segment, axis=1)

# Visualize segments
rfm['Segment'].value_counts().plot(kind='bar', color='darkorange')
plt.title('Customer Segments')
plt.tight_layout()
plt.savefig('customer_segments.png', bbox_inches='tight', dpi=150)
plt.show()

print(rfm.head(10))
