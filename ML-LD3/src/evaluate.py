import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from src.model import tanh, softmax
import pandas as pd

## x' = 2*(x - x_min)/(x_max - x_min) - 1
def show_normalization_formula(scaler, X_test_norm, sample_idx = 0):

    x_min = scaler.data_min_[0]
    x_max = scaler.data_max_[0]
    x_orig = float(scaler.inverse_transform(X_test_norm[sample_idx:sample_idx+1])[0][0])
    x_norm_manual = 2 * (x_orig - x_min) / (x_max - x_min) - 1

    print(f"        Pavyzdys: 1-as įrašas, 1-as požymis (alkoholis)")
    print(f"          x (originalus)  = {x_orig:.6f}")
    print(f"          x_min           = {x_min:.6f}")
    print(f"          x_max           = {x_max:.6f}")
    print(f"          x' (rankinai)   = {x_norm_manual:.6f}")
    print(f"          x' (scaler)     = {X_test_norm[sample_idx][0]:.6f}  ✓")

def show_weights(model):
    print("\n[K.2.4] Visi svoriai po mokymo:")
    for name, value in model.params.items():
        print(f"\n  {name} {value.shape}:")
        print(np.round(value, 4))

def manual_forward_pass(model, X_test, y_test, class_names, sample_idx=0):
    p = model.params
    x = X_test[sample_idx: sample_idx + 1]
    print(f"\n[K.2.5] Rankinis skaičiavimas ({sample_idx+1}-as testavimo įrašas):")

    Z1 = x @ p['W1'] + p['b1']
    A1 = tanh(Z1)
    print(f"\n  1-as paslėptas sluoksnis (tanh):")
    print(f"    Z1 = X·W1 + b1 = {np.round(Z1, 4)}")
    print(f"    A1 = tanh(Z1)  = {np.round(A1, 4)}")

    Z2 = A1 @ p['W2'] + p['b2']
    A2 = tanh(Z2)
    print(f"\n  2-as paslėptas sluoksnis (tanh):")
    print(f"    Z2 = A1·W2 + b2 = {np.round(Z2, 4)}")
    print(f"    A2 = tanh(Z2)   = {np.round(A2, 4)}")

    Z3 = A2 @ p['W3'] + p['b3']
    A3 = softmax(Z3)
    print(f"\n  Išėjimo sluoksnis (softmax → tikimybės):")
    print(f"    Z3 = A2·W3 + b3 = {np.round(Z3, 4)}")
    print(f"    A3 = softmax(Z3)= {np.round(A3, 4)}")

    pred  = np.argmax(A3)
    true  = y_test[sample_idx]
    match = "✓ TEISINGAI" if pred == true else "✗ KLAIDINGAI"
    print(f"\n    Prognozė : klasė {pred} ({class_names[pred]})")
    print(f"    Tikroji  : klasė {true} ({class_names[true]})  {match}")

def print_raw_data(scaler, X_test_norm, y_test, n=5):
     X_orig = scaler.inverse_transform(X_test_norm)
     print(f"\n[K.2.1] Pirmieji {n} testavimo įrašai (originalios reikšmės):")
     print(f"  {'Nr':>3}  {'Klasė':>5}  {'Alkoholis':>10}  "
          f"{'Rūgštis':>8}  {'Pelenai':>8}  {'...(+10)':>8}")
     for i in range(n):
        print(f"  {i+1:>3}  {y_test[i]:>5}  {X_orig[i][0]:>10.4f}  "
              f"{X_orig[i][1]:>8.4f}  {X_orig[i][2]:>8.4f}  ...")
    
def evaluate(model, X_train, y_train, X_test, y_test, class_names):
    train_preds = model.predict(X_train)
    test_preds = model.predict(X_test)

    train_acc = accuracy_score(y_train, train_preds)
    test_acc = accuracy_score(y_test, test_preds)

    print(f"\n[K.2.6] Tikslumų palyginimas:")
    print(f"  Mokymo aibė  : {train_acc*100:.2f}%  ({len(X_train)} įrašų)")
    print(f"  Testavimo aibė: {test_acc*100:.2f}%  ({len(X_test)} įrašų)")

    gap = train_acc - test_acc
    if gap > 0.1:
        print(f"  ⚠  Skirtumas {gap*100:.1f}% – galimas persimokymlas (overfitting)")
    else:
        print(f"  ✓  Skirtumas {gap*100:.1f}% – modelis gerai apibendrina")
 
    print(f"\n  Detali testavimo ataskaita:")
    print(classification_report(y_test, test_preds, target_names=class_names))

    print(f"  Pirmieji 10 spėjimų:")
    print(f"  {'Nr':>3}  {'Tikroji':>10}  {'Prognozė':>10}  {'':>5}")
    for i in range(min(10, len(y_test))):
        mark = "✓" if y_test[i] == test_preds[i] else "✗"
        print(f"  {i+1:>3}  {class_names[y_test[i]]:>10}  "
              f"{class_names[test_preds[i]]:>10}  {mark:>5}")
 
    return train_acc, test_acc

def save_to_excel(model, scaler, X_test, y_test, class_names, filename="rezultatai.xlsx"):
    # Grąžinam į originalias reikšmes
    X_orig = scaler.inverse_transform(X_test)
    
    wine_columns = [
        'Alkoholis', 'Obuoliu_rugstis', 'Pelenai', 'Pelenu_sarmingumas',
        'Magnis', 'Bendras_fenolos', 'Flavonoidai', 'Neflavonoidai',
        'Proantocianidinai', 'Spalvu_intensyvumas', 'Atspalvis',
        'OD280_OD315', 'Prolinas'
    ]
    
    df_data = pd.DataFrame(X_orig, columns=wine_columns)
    df_data['Tikroji_klase'] = [class_names[i] for i in y_test]
    
    preds = model.predict(X_test)
    df_data['Prognoze']   = [class_names[i] for i in preds]
    df_data['Teisingai']  = df_data['Tikroji_klase'] == df_data['Prognoze']

    rows = []
    for name, value in model.params.items():
        flat = value.flatten()
        for i, v in enumerate(flat):
            rows.append({'Svoris': name, 'Indeksas': i, 'Reiksme': round(v, 6)})
    df_weights = pd.DataFrame(rows)

    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        df_data.to_excel(writer, sheet_name='Rezultatai', index=False)
        df_weights.to_excel(writer, sheet_name='Svoriai', index=False)

    print(f"\n[excel] Išsaugota: {filename}")