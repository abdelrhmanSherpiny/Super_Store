import pandas as pd
import plotly.express as px
from dash import Dash, dcc, html

# ---------------- Data Loading ----------------
file_path = 'train.csv'
data = pd.read_csv(file_path, index_col='Row ID')

# Fill missing postal codes
Burlington_Vermont_postalcode = '05401'
data['Postal Code'] = data['Postal Code'].fillna(Burlington_Vermont_postalcode)

# Convert dates
data['Order Date'] = pd.to_datetime(data['Order Date'], format='%d/%m/%Y')
data['Ship Date'] = pd.to_datetime(data['Ship Date'], format='%d/%m/%Y')

# Extract time-based fields
data['Year'] = data['Order Date'].dt.year
data['Month'] = data['Order Date'].dt.month
data['Week'] = data['Order Date'].dt.isocalendar().week
data['Day'] = data['Order Date'].dt.day
data['WeekDay'] = data['Order Date'].dt.day_name()

# Calculate shipping delay in days
data['Shipping Delay'] = (data['Ship Date'] - data['Order Date']).dt.days

# ---------------- Visualizations ----------------

# Time-based charts
fig_year = px.bar(data.groupby('Year')['Sales'].sum().reset_index(), x='Year', y='Sales')
fig_month = px.bar((data.groupby('Month')['Sales'].sum()/4).reset_index(), x='Month', y='Sales')
fig_week = px.bar((data.groupby('Week')['Sales'].sum()/4).reset_index(), x='Week', y='Sales')
fig_day = px.bar((data.groupby('Day')['Sales'].sum()/(12*4)).reset_index(), x='Day', y='Sales')
fig_weekday = px.bar(data.groupby('WeekDay')['Sales'].mean().reset_index(), x='WeekDay', y='Sales')

# Place-based charts
region_sales = data.groupby('Region')['Sales'].sum().reset_index()
region_delay = data.groupby('Region')['Shipping Delay'].mean().reset_index()
region_sales['Delay'] = region_delay['Shipping Delay']
fig_region = px.bar(region_sales, x='Region', y='Sales', color='Delay')

state_sales = data.groupby('State')['Sales'].sum().reset_index()
state_delay = data.groupby('State')['Shipping Delay'].mean().reset_index()
state_sales['Delay'] = state_delay['Shipping Delay']
fig_state = px.bar(state_sales, x='State', y='Sales', color='Delay')

city_sales = data.groupby('City')['Sales'].sum().reset_index()
top_city = city_sales['City'].iloc[city_sales['Sales'].idxmax()]

# Other charts
fig_segment = px.pie(data.groupby('Segment')['Sales'].sum().reset_index(), names='Segment', values='Sales')
fig_shipmode = px.bar(data.groupby('Ship Mode')['Sales'].sum().reset_index(), x='Ship Mode', y='Sales')

product_sales = data.groupby('Product Name')['Sales'].sum().reset_index()
top_product = product_sales['Product Name'].iloc[product_sales['Sales'].idxmax()]

customer_sales = data.groupby('Customer Name')['Sales'].sum().reset_index()
top_customer = customer_sales['Customer Name'].iloc[customer_sales['Sales'].idxmax()]

# Product charts
fig_category_year = px.bar(data.groupby(['Year','Category'])['Sales'].sum().reset_index(),
                           x='Year', y='Sales', color='Category', barmode='group')
fig_subcategory_year = px.bar(data.groupby(['Year','Sub-Category'])['Sales'].sum().reset_index(),
                               x='Year', y='Sales', color='Sub-Category', barmode='group')

# Prediction chart
yearweek1_sales = data.loc[data['Week'] == 1].groupby('Year')['Sales'].sum().reset_index()
fig_yearweek1 = px.bar(yearweek1_sales, x='Year', y='Sales', title='Week 1')

r = 2.1
y0 = 304
predicted_7days = y0*((1+r)**4)

# ---------------- Dash App ----------------
app = Dash(__name__)

app.layout = html.Div([
    html.H1("Sales Dashboard", style={'textAlign': 'center'}),
    dcc.Tabs([
        dcc.Tab(label='Time Analysis', children=[
            dcc.Graph(figure=fig_year),
            dcc.Graph(figure=fig_month),
            dcc.Graph(figure=fig_week),
            dcc.Graph(figure=fig_day),
            dcc.Graph(figure=fig_weekday),
        ]),
        dcc.Tab(label='Place Analysis', children=[
            dcc.Graph(figure=fig_region),
            dcc.Graph(figure=fig_state),
            html.P(f"Top City by Sales: {top_city}")
        ]),
        dcc.Tab(label='Other Analysis', children=[
            dcc.Graph(figure=fig_segment),
            dcc.Graph(figure=fig_shipmode),
            html.P(f"Top Customer by Sales: {top_customer}")
        ]),
        dcc.Tab(label='Product Analysis', children=[
            dcc.Graph(figure=fig_category_year),
            dcc.Graph(figure=fig_subcategory_year),
            html.P(f"Top Product: {top_product}")
        ]),
        dcc.Tab(label='Prediction', children=[
            dcc.Graph(figure=fig_yearweek1),
            html.P(f"Predicted Sales for next 7 days: {predicted_7days:.2f}")
        ]),
    ])
])

if __name__ == '__main__':
    app.run(debug=True)
