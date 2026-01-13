from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
import pandas as pd 
import numpy as np 
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

# 1. Load dataset
data = pd.read_csv('housing.csv')

# 2. Create stratified train-test split based on 'income_cat' feature
data['income_cat'] = pd.cut(data['median_income'],
                             bins=[0., 1.5, 3.0, 4.5, 6., np.inf],
                             labels=[1, 2, 3, 4, 5])
split = StratifiedShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
for train_index, test_index in split.split(data, data['income_cat']):
    strat_train_set =data.loc[train_index].drop('income_cat', axis=1)
    strat_test_set = data.loc[test_index].drop('income_cat', axis=1)

housing = strat_train_set.copy()
housing_labels = housing['median_house_value'].copy()
housing = housing.drop('median_house_value', axis=1)


print (housing_labels.head())

num_attributes=housing.drop('ocean_proximity', axis=1).columns
cat_attributes = ['ocean_proximity']
# 3. Create pipelines for numerical 
num_pipeline= Pipeline([
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])
#4. Create pipeline for categorical attributes
cat_pipeline = Pipeline([
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])
# 5. Combine pipelines using ColumnTransformer
full_pipeline= ColumnTransformer([
    ('num',num_pipeline,num_attributes),
    ('cat',cat_pipeline,cat_attributes)
])
#6 Transform the data 
housing_prepared= full_pipeline.fit_transform(housing)
print(housing_prepared.shape)


#7.train the model Linear Regression
lin_reg= LinearRegression()
lin_reg.fit(housing_prepared,housing_labels)
lin_predictions= lin_reg.predict(housing_prepared)
lin_rmse= root_mean_squared_error(housing_labels, lin_predictions)
print("Linear Regression RMSE:", lin_rmse)


#8.train the model Decision Tree Regression
tree_reg= DecisionTreeRegressor()
tree_reg.fit(housing_prepared,housing_labels)
tree_predictions= tree_reg.predict(housing_prepared)
#tree_rmse= root_mean_squared_error(housing_labels, tree_predictions)
tree_rmses= - cross_val_score(tree_reg, housing_prepared, housing_labels,scoring='neg_mean_squared_error', cv=10)
print('Decision Tree Regression RMSE Cross-Validation:')
print(pd.Series(tree_rmses).describe())
#9.train the model Random Forest Regression
forest_reg= RandomForestRegressor()
forest_reg.fit(housing_prepared,housing_labels)
forest_predictions= forest_reg.predict(housing_prepared)
forest_rmse= root_mean_squared_error(housing_labels, forest_predictions)
forests_rmses= - cross_val_score(forest_reg, housing_prepared, housing_labels,scoring='neg_mean_squared_error', cv=10)
print('Random Forest Regression RMSE Cross-Validation:')
np.sqrt(forests_rmses)
print(pd.Series(forests_rmses).describe())
print("Random Forest Regression RMSE:", forest_rmse)

