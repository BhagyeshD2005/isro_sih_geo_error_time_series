import os
import io
import base64
from flask import Flask, render_template, request, jsonify
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size
app.config['UPLOAD_FOLDER'] = 'uploads'

# Create upload folder if it doesn't exist
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

def analyze_satellite_data(geo_file, meo_file, meo2_file):
    """Perform satellite error analysis on uploaded files"""
    results = {}
    
    try:
        # Load data from uploaded files
        geo_data = pd.read_csv(geo_file, sep='\t')
        meo_data = pd.read_csv(meo_file, sep='\t')
        meo2_data = pd.read_csv(meo2_file, sep='\t')
        
        # Clean column names (remove extra spaces)
        geo_data.columns = geo_data.columns.str.strip()
        meo_data.columns = meo_data.columns.str.strip()
        meo2_data.columns = meo2_data.columns.str.strip()
        
        # Standardize column names
        def standardize_columns(df):
            col_mapping = {}
            for col in df.columns:
                if 'x_error' in col.lower():
                    col_mapping[col] = 'x_error (m)'
                elif 'y_error' in col.lower():
                    col_mapping[col] = 'y_error (m)'
                elif 'z_error' in col.lower():
                    col_mapping[col] = 'z_error (m)'
                elif 'satclockerror' in col.lower():
                    col_mapping[col] = 'satclockerror (m)'
            return df.rename(columns=col_mapping)
        
        geo_data = standardize_columns(geo_data)
        meo_data = standardize_columns(meo_data)
        meo2_data = standardize_columns(meo2_data)
        
        # Convert numeric columns and handle any parsing errors
        numeric_cols = ['x_error (m)', 'y_error (m)', 'z_error (m)', 'satclockerror (m)']
        for col in numeric_cols:
            if col in geo_data.columns:
                geo_data[col] = pd.to_numeric(geo_data[col], errors='coerce')
            if col in meo_data.columns:
                meo_data[col] = pd.to_numeric(meo_data[col], errors='coerce')
            if col in meo2_data.columns:
                meo2_data[col] = pd.to_numeric(meo2_data[col], errors='coerce')
        
        # Remove any rows with NaN values
        geo_data = geo_data.dropna()
        meo_data = meo_data.dropna()
        meo2_data = meo2_data.dropna()
        
        if len(geo_data) == 0 or len(meo_data) == 0 or len(meo2_data) == 0:
            raise ValueError("One or more data files contain no valid data after cleaning")
        
        results['load_success'] = True
        results['geo_samples'] = len(geo_data)
        results['meo_samples'] = len(meo_data)
        results['meo2_samples'] = len(meo2_data)
        
        # Add satellite type label
        geo_data['satellite_type'] = 'GEO'
        meo_data['satellite_type'] = 'MEO'
        meo2_data['satellite_type'] = 'MEO2'
        
        # Combine all datasets
        all_data = pd.concat([geo_data, meo_data, meo2_data], ignore_index=True)
        
        # Parse datetime
        all_data['datetime'] = pd.to_datetime(all_data['utc_time'], format='%m-%d-%Y %H:%M')
        all_data = all_data.sort_values('datetime').reset_index(drop=True)
        
        # Calculate total position error
        all_data['total_error'] = np.sqrt(
            all_data['x_error (m)']**2 + 
            all_data['y_error (m)']**2 + 
            all_data['z_error (m)']**2
        )
        
        results['total_samples'] = len(all_data)
        results['date_range'] = {
            'start': str(all_data['datetime'].min()),
            'end': str(all_data['datetime'].max())
        }
        
        # Feature engineering
        all_data['hour'] = all_data['datetime'].dt.hour
        all_data['day'] = all_data['datetime'].dt.day
        all_data['day_of_week'] = all_data['datetime'].dt.dayofweek
        all_data['hour_sin'] = np.sin(2 * np.pi * all_data['hour'] / 24)
        all_data['hour_cos'] = np.cos(2 * np.pi * all_data['hour'] / 24)
        
        # Encode satellite type
        sat_type_map = {'GEO': 0, 'MEO': 1, 'MEO2': 2}
        all_data['sat_type_encoded'] = all_data['satellite_type'].map(sat_type_map)
        
        # Split data chronologically
        split_idx = int(0.8 * len(all_data))
        train_data = all_data.iloc[:split_idx].copy()
        test_data = all_data.iloc[split_idx:].copy()
        
        # Prepare features
        feature_cols = ['hour', 'day', 'day_of_week', 'hour_sin', 'hour_cos', 
                        'sat_type_encoded', 'satclockerror (m)']
        target_col = 'total_error'
        
        X_train = train_data[feature_cols]
        y_train = train_data[target_col]
        X_test = test_data[feature_cols]
        y_test = test_data[target_col]
        
        # Final check for NaN values
        X_train = X_train.dropna()
        y_train = y_train[X_train.index]
        X_test = X_test.dropna()
        y_test = y_test[X_test.index]
        
        # Train Random Forest model
        rf_model = RandomForestRegressor(n_estimators=100, max_depth=15, random_state=42, n_jobs=-1)
        rf_model.fit(X_train, y_train)
        
        # Make predictions
        y_train_pred = rf_model.predict(X_train)
        y_test_pred = rf_model.predict(X_test)
        
        # Calculate metrics
        results['metrics'] = {
            'train_rmse': float(np.sqrt(mean_squared_error(y_train, y_train_pred))),
            'test_rmse': float(np.sqrt(mean_squared_error(y_test, y_test_pred))),
            'train_r2': float(r2_score(y_train, y_train_pred)),
            'test_r2': float(r2_score(y_test, y_test_pred)),
            'train_mae': float(mean_absolute_error(y_train, y_train_pred)),
            'test_mae': float(mean_absolute_error(y_test, y_test_pred))
        }
        
        # Statistics by satellite type
        sat_stats = {}
        for sat_type in ['GEO', 'MEO', 'MEO2']:
            data_subset = all_data[all_data['satellite_type'] == sat_type]
            sat_stats[sat_type] = {
                'count': int(len(data_subset)),
                'mean_error': float(data_subset['total_error'].mean()),
                'median_error': float(data_subset['total_error'].median()),
                'std_error': float(data_subset['total_error'].std()),
                'max_error': float(data_subset['total_error'].max()),
                'p95_error': float(data_subset['total_error'].quantile(0.95))
            }
        results['sat_stats'] = sat_stats
        
        # Feature importance
        importance = rf_model.feature_importances_
        results['feature_importance'] = {
            feature_cols[i]: float(importance[i]) 
            for i in range(len(feature_cols))
        }
        
        # Generate visualization
        results['plot'] = generate_plots(all_data, train_data, test_data, 
                                         y_test, y_test_pred, rf_model, 
                                         feature_cols, results['metrics']['test_r2'])
        
    except Exception as e:
        results['error'] = str(e)
        results['load_success'] = False
    
    return results

def generate_plots(all_data, train_data, test_data, y_test, y_test_pred, rf_model, feature_cols, test_r2):
    """Generate analysis plots and return as base64 encoded image"""
    fig = plt.figure(figsize=(18, 12))
    fig.suptitle('Satellite Positioning Error Analysis', fontsize=16, fontweight='bold')
    
    # 1. Time series by satellite type
    ax1 = plt.subplot(3, 4, 1)
    for sat_type in ['GEO', 'MEO', 'MEO2']:
        data_subset = all_data[all_data['satellite_type'] == sat_type]
        ax1.plot(data_subset['datetime'], data_subset['total_error'], 
                 alpha=0.6, label=sat_type, linewidth=1)
    ax1.axvline(x=train_data['datetime'].iloc[-1], color='r', 
                linestyle='--', linewidth=2, label='Train/Test Split')
    ax1.set_xlabel('Date')
    ax1.set_ylabel('Total Position Error (m)')
    ax1.set_title('Position Error by Satellite Type')
    ax1.legend(loc='upper left', fontsize=8)
    ax1.grid(True, alpha=0.3)
    ax1.tick_params(axis='x', rotation=45)
    
    # 2. Error components comparison
    ax2 = plt.subplot(3, 4, 2)
    error_means = all_data.groupby('satellite_type')[
        ['x_error (m)', 'y_error (m)', 'z_error (m)']].mean()
    x_pos = np.arange(len(error_means))
    width = 0.25
    ax2.bar(x_pos - width, np.abs(error_means['x_error (m)']), width, 
            label='X Error', alpha=0.8)
    ax2.bar(x_pos, np.abs(error_means['y_error (m)']), width, 
            label='Y Error', alpha=0.8)
    ax2.bar(x_pos + width, np.abs(error_means['z_error (m)']), width, 
            label='Z Error', alpha=0.8)
    ax2.set_xticks(x_pos)
    ax2.set_xticklabels(error_means.index)
    ax2.set_ylabel('Mean Absolute Error (m)')
    ax2.set_title('Error Components by Satellite')
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3, axis='y')
    
    # 3. Predictions vs actual
    ax3 = plt.subplot(3, 4, 3)
    ax3.plot(test_data['datetime'].values, y_test.values, 
             'b-', alpha=0.6, label='Actual', linewidth=1.5)
    ax3.plot(test_data['datetime'].values, y_test_pred, 
             'r-', alpha=0.7, label='Predicted', linewidth=1)
    ax3.set_xlabel('Date')
    ax3.set_ylabel('Total Error (m)')
    ax3.set_title(f'Test Predictions (R²={test_r2:.3f})')
    ax3.legend(fontsize=8)
    ax3.grid(True, alpha=0.3)
    ax3.tick_params(axis='x', rotation=45)
    
    # 4. Prediction scatter
    ax4 = plt.subplot(3, 4, 4)
    ax4.scatter(y_test, y_test_pred, alpha=0.5, s=20, c='green')
    lims = [0, max(y_test.max(), y_test_pred.max())]
    ax4.plot(lims, lims, 'r--', lw=2, label='Perfect Prediction')
    ax4.set_xlabel('Actual Error (m)')
    ax4.set_ylabel('Predicted Error (m)')
    ax4.set_title('Prediction Accuracy')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    # 5. Residuals
    ax5 = plt.subplot(3, 4, 5)
    residuals = y_test - y_test_pred
    ax5.scatter(y_test_pred, residuals, alpha=0.5, s=15, c='purple')
    ax5.axhline(y=0, color='r', linestyle='--', linewidth=2)
    ax5.set_xlabel('Predicted Error (m)')
    ax5.set_ylabel('Residuals (m)')
    ax5.set_title('Residual Analysis')
    ax5.grid(True, alpha=0.3)
    
    # 6. Error distribution
    ax6 = plt.subplot(3, 4, 6)
    for sat_type in ['GEO', 'MEO', 'MEO2']:
        data_subset = all_data[all_data['satellite_type'] == sat_type]
        ax6.hist(data_subset['total_error'], bins=30, alpha=0.5, 
                 label=sat_type, density=True)
    ax6.set_xlabel('Total Position Error (m)')
    ax6.set_ylabel('Density')
    ax6.set_title('Error Distribution')
    ax6.legend(fontsize=8)
    ax6.grid(True, alpha=0.3)
    
    # 7. Hourly pattern
    ax7 = plt.subplot(3, 4, 7)
    hourly_stats = all_data.groupby(['hour', 'satellite_type'])['total_error'].mean().unstack()
    hourly_stats.plot(ax=ax7, marker='o', linewidth=2)
    ax7.set_xlabel('Hour of Day')
    ax7.set_ylabel('Mean Total Error (m)')
    ax7.set_title('Diurnal Error Pattern')
    ax7.legend(title='Satellite', fontsize=8)
    ax7.grid(True, alpha=0.3)
    
    # 8. Feature importance
    ax8 = plt.subplot(3, 4, 8)
    importance = rf_model.feature_importances_
    indices = np.argsort(importance)[::-1]
    feature_names = [feature_cols[i] for i in indices]
    colors = plt.cm.viridis(np.linspace(0, 1, len(feature_names)))
    ax8.barh(range(len(importance)), importance[indices], color=colors)
    ax8.set_yticks(range(len(importance)))
    ax8.set_yticklabels(feature_names, fontsize=8)
    ax8.set_xlabel('Importance')
    ax8.set_title('Feature Importance')
    ax8.grid(True, alpha=0.3, axis='x')
    
    # 9. Clock error vs position error
    ax9 = plt.subplot(3, 4, 9)
    for sat_type in ['GEO', 'MEO', 'MEO2']:
        data_subset = all_data[all_data['satellite_type'] == sat_type]
        ax9.scatter(data_subset['satclockerror (m)'], 
                    data_subset['total_error'], 
                    alpha=0.4, s=10, label=sat_type)
    ax9.set_xlabel('Satellite Clock Error (m)')
    ax9.set_ylabel('Total Position Error (m)')
    ax9.set_title('Clock vs Position Error')
    ax9.legend(fontsize=8)
    ax9.grid(True, alpha=0.3)
    
    # 10. Box plot
    ax10 = plt.subplot(3, 4, 10)
    box_data = [all_data[all_data['satellite_type'] == st]['total_error'] 
                for st in ['GEO', 'MEO', 'MEO2']]
    bp = ax10.boxplot(box_data, labels=['GEO', 'MEO', 'MEO2'], patch_artist=True)
    colors = ['lightblue', 'lightgreen', 'lightcoral']
    for patch, color in zip(bp['boxes'], colors):
        patch.set_facecolor(color)
    ax10.set_ylabel('Total Position Error (m)')
    ax10.set_title('Error Distribution by Satellite')
    ax10.grid(True, alpha=0.3, axis='y')
    
    # 11. XYZ components
    ax11 = plt.subplot(3, 4, 11)
    sample_data = train_data[::5]
    ax11.plot(sample_data['datetime'], sample_data['x_error (m)'], 
              'r-', alpha=0.6, label='X', linewidth=1)
    ax11.plot(sample_data['datetime'], sample_data['y_error (m)'], 
              'g-', alpha=0.6, label='Y', linewidth=1)
    ax11.plot(sample_data['datetime'], sample_data['z_error (m)'], 
              'b-', alpha=0.6, label='Z', linewidth=1)
    ax11.set_xlabel('Date')
    ax11.set_ylabel('Error (m)')
    ax11.set_title('XYZ Error Components')
    ax11.legend(fontsize=8)
    ax11.grid(True, alpha=0.3)
    ax11.tick_params(axis='x', rotation=45)
    
    # 12. Cumulative distribution
    ax12 = plt.subplot(3, 4, 12)
    for sat_type in ['GEO', 'MEO', 'MEO2']:
        data_subset = all_data[all_data['satellite_type'] == sat_type].sort_values('total_error')
        cumulative = np.arange(1, len(data_subset) + 1) / len(data_subset) * 100
        ax12.plot(data_subset['total_error'], cumulative, 
                  linewidth=2, label=sat_type)
    ax12.set_xlabel('Total Position Error (m)')
    ax12.set_ylabel('Cumulative Percentage (%)')
    ax12.set_title('Cumulative Error Distribution')
    ax12.legend(fontsize=8)
    ax12.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Convert plot to base64 string
    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
    buf.seek(0)
    plot_data = base64.b64encode(buf.read()).decode('utf-8')
    plt.close()
    
    return plot_data

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analyze', methods=['POST'])
def analyze():
    if 'geo_file' not in request.files or 'meo_file' not in request.files or 'meo2_file' not in request.files:
        return jsonify({'error': 'All three files are required'}), 400
    
    geo_file = request.files['geo_file']
    meo_file = request.files['meo_file']
    meo2_file = request.files['meo2_file']
    
    if geo_file.filename == '' or meo_file.filename == '' or meo2_file.filename == '':
        return jsonify({'error': 'All three files must be selected'}), 400
    
    try:
        results = analyze_satellite_data(geo_file, meo_file, meo2_file)
        return jsonify(results)
    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)