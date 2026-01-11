import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Налаштування стилю
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# Завантаження даних
print("Завантаження даних...")
seasons = pd.read_csv('Seasons_Stats.csv', index_col=0)
players = pd.read_csv('Players.csv', index_col=0)

# Базова інформація про датасет
print(f"\nРозмір датасету Seasons_Stats: {seasons.shape}")
print(f"Розмір датасету Players: {players.shape}")
print(f"\nПерші рядки:")
print(seasons.head())

# ============================================================================
# СТВОРЕННЯ НОВИХ ФІЧЕЙ
# ============================================================================

print("\n" + "="*80)
print("СТВОРЕННЯ НОВИХ ФІЧЕЙ")
print("="*80)

# 1. ЕФЕКТИВНІСТЬ ГРИ (Game Efficiency)
# Комбінує очки, підбори, асисти, перехоплення та блоки
seasons['Game_Efficiency'] = (
    seasons['PTS'] + 
    seasons['TRB'] + 
    seasons['AST'] + 
    seasons['STL'] + 
    seasons['BLK'] - 
    seasons['TOV']
) / seasons['G']
print("\n1. Game_Efficiency створено (середня ефективність за гру)")

# 2. ПОКАЗНИК УНІВЕРСАЛЬНОСТІ (Versatility Score)
# Оцінює наскільки гравець вносить вклад в різні аспекти гри
seasons['Versatility_Score'] = (
    (seasons['PTS'] / seasons['G']).fillna(0) * 0.3 +
    (seasons['TRB'] / seasons['G']).fillna(0) * 0.25 +
    (seasons['AST'] / seasons['G']).fillna(0) * 0.25 +
    (seasons['STL'] / seasons['G']).fillna(0) * 0.1 +
    (seasons['BLK'] / seasons['G']).fillna(0) * 0.1
)
print("2. Versatility_Score створено (універсальність гравця)")

# 3. ПОКАЗНИК ДОВГОЛІТТЯ КАР'ЄРИ (Career Longevity)
# Скільки років гравець грає в лізі
career_length = seasons.groupby('Player')['Year'].agg(['min', 'max', 'count'])
career_length['Career_Length'] = career_length['max'] - career_length['min'] + 1
seasons = seasons.merge(
    career_length[['Career_Length']], 
    left_on='Player', 
    right_index=True, 
    how='left'
)
print("3. Career_Length створено (довголіття кар'єри в роках)")

# 4. КОЕФІЦІЄНТ СТАБІЛЬНОСТІ (Consistency Rating)
# Наскільки стабільно гравець показує результати
def calculate_consistency(group):
    if len(group) < 3:
        return pd.Series({'Consistency_Rating': np.nan})
    pts_cv = group['PTS'].std() / group['PTS'].mean() if group['PTS'].mean() > 0 else np.nan
    return pd.Series({'Consistency_Rating': 1 / (1 + pts_cv) if not np.isnan(pts_cv) else np.nan})

consistency = seasons.groupby('Player').apply(calculate_consistency)
seasons = seasons.merge(consistency, left_on='Player', right_index=True, how='left')
print("4. Consistency_Rating створено (стабільність виступів)")

# 5. ІНДЕКС ЗРОСТАННЯ (Growth Index)
# Показує зростання продуктивності гравця
def calculate_growth(group):
    if len(group) < 2:
        return pd.Series({'Growth_Index': 0})
    group = group.sort_values('Year')
    pts_per_game = (group['PTS'] / group['G']).values
    if len(pts_per_game) > 1:
        growth = (pts_per_game[-1] - pts_per_game[0]) / len(pts_per_game)
    else:
        growth = 0
    return pd.Series({'Growth_Index': growth})

growth = seasons.groupby('Player').apply(calculate_growth)
seasons = seasons.merge(growth, left_on='Player', right_index=True, how='left')
print("5. Growth_Index створено (індекс зростання продуктивності)")

# 6. КОЕФІЦІЄНТ ДОСВІДУ (Experience Factor)
# Вік відносно кар'єри
seasons['Experience_Factor'] = seasons['Age'] - seasons['Age'].min() + 1
print("6. Experience_Factor створено (фактор досвіду)")

# 7. ПОКАЗНИК РИЗИКОВАНОЇ ГРИ (Risk Index)
# Високий коефіцієнт втрат м'яча відносно використання
seasons['Risk_Index'] = (seasons['TOV%'].fillna(0) / (seasons['USG%'].fillna(1) + 1)) * 100
print("7. Risk_Index створено (індекс ризикованості гри)")

# 8. ЕФЕКТИВНІСТЬ ЗАХИСТУ (Defensive Impact)
# Комбінація захисних показників
seasons['Defensive_Impact'] = (
    seasons['STL'].fillna(0) * 1.5 + 
    seasons['BLK'].fillna(0) * 2.0 + 
    seasons['DRB'].fillna(0) * 0.5
) / seasons['G'].fillna(1)
print("8. Defensive_Impact створено (вплив на захист)")

# 9. КОЕФІЦІЄНТ СТВОРЕННЯ МОМЕНТІВ (Playmaking Score)
# Асисти відносно часу гри
seasons['Playmaking_Score'] = (
    seasons['AST'].fillna(0) / seasons['MP'].fillna(1)
) * 48  # Нормалізовано на 48 хвилин гри
print("9. Playmaking_Score створено (здатність створювати моменти)")

# 10. ІНДЕКС ЦІННОСТІ СЕЗОНУ (Season Value Index)
# Комплексний показник цінності гравця в сезоні
seasons['Season_Value_Index'] = (
    seasons['PTS'].fillna(0) * 0.4 +
    seasons['TRB'].fillna(0) * 0.15 +
    seasons['AST'].fillna(0) * 0.15 +
    seasons['WS'].fillna(0) * 10 +
    seasons['VORP'].fillna(0) * 20
) / seasons['G'].fillna(1)
print("10. Season_Value_Index створено (індекс цінності сезону)")

print("\nВсі 10 нових фічей успішно створено!")

# Збереження оновленого датасету
seasons.to_csv('Seasons_Stats_Enhanced.csv')
print("\nОновлений датасет збережено як 'Seasons_Stats_Enhanced.csv'")

# ============================================================================
# ВІЗУАЛІЗАЦІЇ
# ============================================================================

print("\n" + "="*80)
print("СТВОРЕННЯ ВІЗУАЛІЗАЦІЙ")
print("="*80)

# Підготовка даних для візуалізацій
recent_seasons = seasons[seasons['Year'] >= 2000].copy()
modern_era = seasons[seasons['Year'] >= 1980].copy()

# Створення фігур
fig = plt.figure(figsize=(20, 24))

# ============================================================================
# ГРАФІК 1: Розподіл очок за гру по сезонах
# ============================================================================
ax1 = plt.subplot(4, 3, 1)
pts_per_game = seasons.groupby('Year')['PTS'].sum() / seasons.groupby('Year')['G'].sum()
ax1.plot(pts_per_game.index, pts_per_game.values, linewidth=2, color='darkblue')
ax1.fill_between(pts_per_game.index, pts_per_game.values, alpha=0.3, color='lightblue')
ax1.set_title('1. Середні очки за гру по сезонах (1950-2017)', fontsize=12, fontweight='bold')
ax1.set_xlabel('Рік')
ax1.set_ylabel('Очки за гру')
ax1.grid(True, alpha=0.3)

# ============================================================================
# ГРАФІК 2: Топ-20 гравців за Game_Efficiency
# ============================================================================
ax2 = plt.subplot(4, 3, 2)
top_efficiency = seasons.nlargest(20, 'Game_Efficiency')[['Player', 'Game_Efficiency', 'Year']]
colors = plt.cm.viridis(np.linspace(0, 1, 20))
bars = ax2.barh(range(20), top_efficiency['Game_Efficiency'].values, color=colors)
ax2.set_yticks(range(20))
ax2.set_yticklabels([f"{p[:15]} ({y})" for p, y in zip(top_efficiency['Player'], top_efficiency['Year'])], fontsize=8)
ax2.set_title('2. ТОП-20 гравців за ефективністю гри', fontsize=12, fontweight='bold')
ax2.set_xlabel('Game Efficiency')
ax2.invert_yaxis()

# ============================================================================
# ГРАФІК 3: Розподіл Versatility_Score
# ============================================================================
ax3 = plt.subplot(4, 3, 3)
versatility_data = seasons['Versatility_Score'].dropna()
ax3.hist(versatility_data, bins=50, color='coral', alpha=0.7, edgecolor='black')
ax3.axvline(versatility_data.mean(), color='red', linestyle='--', linewidth=2, label=f'Середнє: {versatility_data.mean():.2f}')
ax3.axvline(versatility_data.median(), color='green', linestyle='--', linewidth=2, label=f'Медіана: {versatility_data.median():.2f}')
ax3.set_title('3. Розподіл універсальності гравців', fontsize=12, fontweight='bold')
ax3.set_xlabel('Versatility Score')
ax3.set_ylabel('Частота')
ax3.legend()
ax3.grid(True, alpha=0.3)

# ============================================================================
# ГРАФІК 4: Зв'язок між віком та продуктивністю
# ============================================================================
ax4 = plt.subplot(4, 3, 4)
age_performance = seasons.groupby('Age').agg({
    'PTS': 'mean',
    'TRB': 'mean',
    'AST': 'mean'
}).reset_index()
ax4.plot(age_performance['Age'], age_performance['PTS'], marker='o', label='Очки', linewidth=2)
ax4.plot(age_performance['Age'], age_performance['TRB'], marker='s', label='Підбори', linewidth=2)
ax4.plot(age_performance['Age'], age_performance['AST'], marker='^', label='Асисти', linewidth=2)
ax4.set_title('4. Продуктивність залежно від віку', fontsize=12, fontweight='bold')
ax4.set_xlabel('Вік')
ax4.set_ylabel('Середнє значення')
ax4.legend()
ax4.grid(True, alpha=0.3)

# ============================================================================
# ГРАФІК 5: Career_Length - розподіл довголіття кар'єри
# ============================================================================
ax5 = plt.subplot(4, 3, 5)
career_lengths = seasons.groupby('Player')['Career_Length'].first().dropna()
ax5.hist(career_lengths, bins=30, color='teal', alpha=0.7, edgecolor='black')
ax5.set_title('5. Розподіл довжини кар\'єри гравців', fontsize=12, fontweight='bold')
ax5.set_xlabel('Років в НБА')
ax5.set_ylabel('Кількість гравців')
ax5.axvline(career_lengths.mean(), color='red', linestyle='--', linewidth=2, label=f'Середнє: {career_lengths.mean():.1f}')
ax5.legend()
ax5.grid(True, alpha=0.3)

# ============================================================================
# ГРАФІК 6: Кореляційна матриця нових фічей
# ============================================================================
ax6 = plt.subplot(4, 3, 6)
new_features = ['Game_Efficiency', 'Versatility_Score', 'Career_Length', 
                'Consistency_Rating', 'Growth_Index', 'Defensive_Impact']
corr_matrix = seasons[new_features].corr()
sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', center=0, 
            square=True, ax=ax6, cbar_kws={'shrink': 0.8})
ax6.set_title('6. Кореляція між новими фічами', fontsize=12, fontweight='bold')

# ============================================================================
# ГРАФІК 7: Еволюція стилю гри (3-point attempts)
# ============================================================================
ax7 = plt.subplot(4, 3, 7)
three_point_evolution = modern_era.groupby('Year')['3PA'].mean()
ax7.plot(three_point_evolution.index, three_point_evolution.values, 
         linewidth=3, color='orange', marker='o')
ax7.fill_between(three_point_evolution.index, three_point_evolution.values, 
                  alpha=0.3, color='orange')
ax7.set_title('7. Еволюція 3-очкових кидків (1980-2017)', fontsize=12, fontweight='bold')
ax7.set_xlabel('Рік')
ax7.set_ylabel('Середня к-ть спроб за сезон')
ax7.grid(True, alpha=0.3)

# ============================================================================
# ГРАФІК 8: Розподіл позицій гравців
# ============================================================================
ax8 = plt.subplot(4, 3, 8)
position_counts = seasons['Pos'].value_counts().head(10)
colors_pie = plt.cm.Set3(np.linspace(0, 1, len(position_counts)))
wedges, texts, autotexts = ax8.pie(position_counts.values, labels=position_counts.index, 
                                     autopct='%1.1f%%', colors=colors_pie, startangle=90)
ax8.set_title('8. Розподіл гравців за позиціями (TOP-10)', fontsize=12, fontweight='bold')

# ============================================================================
# ГРАФІК 9: Growth_Index - зростання vs стагнація
# ============================================================================
ax9 = plt.subplot(4, 3, 9)
growth_data = seasons.groupby('Player')['Growth_Index'].first().dropna()
positive_growth = (growth_data > 0).sum()
negative_growth = (growth_data < 0).sum()
neutral_growth = (growth_data == 0).sum()

bars = ax9.bar(['Зростання', 'Спад', 'Стабільність'], 
               [positive_growth, negative_growth, neutral_growth],
               color=['green', 'red', 'gray'], alpha=0.7)
ax9.set_title('9. Індекс зростання продуктивності гравців', fontsize=12, fontweight='bold')
ax9.set_ylabel('Кількість гравців')
for bar in bars:
    height = bar.get_height()
    ax9.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}',
            ha='center', va='bottom', fontweight='bold')
ax9.grid(True, alpha=0.3, axis='y')

# ============================================================================
# ГРАФІК 10: Defensive_Impact по позиціях
# ============================================================================
ax10 = plt.subplot(4, 3, 10)
top_positions = ['C', 'PF', 'SF', 'SG', 'PG']
defense_by_pos = seasons[seasons['Pos'].isin(top_positions)].groupby('Pos')['Defensive_Impact'].mean().reindex(top_positions)
colors_def = ['#e74c3c', '#3498db', '#2ecc71', '#f39c12', '#9b59b6']
bars = ax10.bar(defense_by_pos.index, defense_by_pos.values, color=colors_def, alpha=0.8)
ax10.set_title('10. Вплив на захист за позиціями', fontsize=12, fontweight='bold')
ax10.set_xlabel('Позиція')
ax10.set_ylabel('Defensive Impact')
ax10.grid(True, alpha=0.3, axis='y')

# ============================================================================
# ГРАФІК 11: Season_Value_Index - TOP гравці сучасності
# ============================================================================
ax11 = plt.subplot(4, 3, 11)
modern_top = recent_seasons.nlargest(15, 'Season_Value_Index')[['Player', 'Season_Value_Index', 'Year']]
colors_modern = plt.cm.plasma(np.linspace(0, 1, 15))
bars = ax11.barh(range(15), modern_top['Season_Value_Index'].values, color=colors_modern)
ax11.set_yticks(range(15))
ax11.set_yticklabels([f"{p[:12]} ({y})" for p, y in zip(modern_top['Player'], modern_top['Year'])], fontsize=8)
ax11.set_title('11. Найціннніші сезони (2000-2017)', fontsize=12, fontweight='bold')
ax11.set_xlabel('Season Value Index')
ax11.invert_yaxis()

# ============================================================================
# ГРАФІК 12: Risk_Index vs Consistency_Rating
# ============================================================================
ax12 = plt.subplot(4, 3, 12)
scatter_data = seasons[['Risk_Index', 'Consistency_Rating']].dropna()
scatter_sample = scatter_data.sample(n=min(2000, len(scatter_data)))
scatter = ax12.scatter(scatter_sample['Risk_Index'], scatter_sample['Consistency_Rating'],
                       alpha=0.5, c=scatter_sample['Risk_Index'], cmap='RdYlGn_r', s=30)
ax12.set_title('12. Ризикованість vs Стабільність', fontsize=12, fontweight='bold')
ax12.set_xlabel('Risk Index')
ax12.set_ylabel('Consistency Rating')
plt.colorbar(scatter, ax=ax12, label='Risk Level')
ax12.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('nba_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
print("\n✓ Графіки збережено як 'nba_comprehensive_analysis.png'")

# ============================================================================
# СТАТИСТИЧНИЙ ЗВІТ
# ============================================================================

print("\n" + "="*80)
print("СТАТИСТИЧНИЙ ЗВІТ ПО НОВИМ ФІЧАМ")
print("="*80)

new_features_all = ['Game_Efficiency', 'Versatility_Score', 'Career_Length', 
                    'Consistency_Rating', 'Growth_Index', 'Experience_Factor',
                    'Risk_Index', 'Defensive_Impact', 'Playmaking_Score', 
                    'Season_Value_Index']

for feature in new_features_all:
    if feature in seasons.columns:
        data = seasons[feature].dropna()
        print(f"\n{feature}:")
        print(f"  Середнє: {data.mean():.2f}")
        print(f"  Медіана: {data.median():.2f}")
        print(f"  Std: {data.std():.2f}")
        print(f"  Min: {data.min():.2f}")
        print(f"  Max: {data.max():.2f}")

print("\n" + "="*80)
print("АНАЛІЗ ЗАВЕРШЕНО!")
print("="*80)
print("\nФайли створено:")
print("  1. nba_comprehensive_analysis.png - 12 графіків")
print("  2. Seasons_Stats_Enhanced.csv - датасет з новими фічами")
print("\nНові фічі додано:")
for i, feature in enumerate(new_features_all, 1):
    print(f"  {i}. {feature}")