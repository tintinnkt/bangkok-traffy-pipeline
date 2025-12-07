import pandas as pd
import matplotlib.pyplot as plt
# ==========================================
# 4. Visualization
# ==========================================
def visualize_results(model, X_test, y_test, target_cols):
    """สร้างกราฟแสดงผลลัพธ์"""
    print("Generating visualizations...")
    predictions = model.predict(X_test)
    pred_df = pd.DataFrame(predictions, columns=target_cols, index=X_test.index)

    # ตัวอย่างการ Plot: เปรียบเทียบค่าจริง vs ค่าพยากรณ์ ของ Category แรก
    first_target = target_cols[0]
    plt.figure(figsize=(12, 6))
    plt.plot(y_test[first_target].values[:100], label='Actual', marker='o')
    plt.plot(pred_df[first_target].values[:100], label='Predicted', marker='x')
    plt.title(f'Actual vs Predicted: {first_target} (First 100 samples)')
    plt.legend()
    plt.grid(True)
    plt.show()
