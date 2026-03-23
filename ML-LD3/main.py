import numpy as np
from src.data     import prepare_data
from src.model    import NeuralNetwork
from src.train    import train
from src.evaluate import (print_raw_data, show_normalization_formula,
                          show_weights, manual_forward_pass, evaluate, save_to_excel)

np.random.seed(42)

print("=" * 65)
print("  ND3 – DIRBTINIS NEURONINIS TINKLAS  |  Wine duomenų aibė")
print("=" * 65)

X_train, X_test, y_train, y_test, scaler, dataset = prepare_data()
class_names = list(dataset.target_names)
n_input     = X_train.shape[1]
n_output    = len(class_names)

model = NeuralNetwork(n_input=n_input, n_output=n_output, hidden1=3, hidden2=4)

losses = train(model, X_train, y_train, epochs=1000, lr=0.01, print_every=200)

print("\n" + "=" * 65)
print("  K.2 – SKAIČIUOKLĖ")
print("=" * 65)

print_raw_data(scaler, X_test, y_test, n=5)
show_normalization_formula(scaler, X_test)
print(f"\n[K.2.3] Testavimo aibė: {X_test.shape}, "
      f"intervalas [{X_test.min():.2f}, {X_test.max():.2f}]")
show_weights(model)
manual_forward_pass(model, X_test, y_test, class_names)
evaluate(model, X_train, y_train, X_test, y_test, class_names)
save_to_excel(model, scaler, X_test, y_test, class_names)