import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np


def draw_impact_DD_q0(prefix_path):
    y_no = []
    y_with = []
    angle = [0, '0.3', '0.5', '0.8', '1']
    for i in range(len(angle)):
        program_name = 'Rotation-' + f'{angle[i]}-1.qasm'
        new_program_path = os.path.join(prefix_path, program_name)
        df = pd.read_csv(f'{new_program_path}_all_el_fidelity.txt')
        first_value = float(df.iloc[0, 0])
        last_value = float(df.iloc[-1, 0])
        y_no.append(first_value)
        y_with.append(last_value)

    x = ['0', 'Π/3', 'Π/2', '2Π/3', 'Π']
    # x = np.array([0, np.pi / 3, np.pi / 2, 2 * np.pi / 3, np.pi])
    # plt.xticks(ticks=x, labels=[r'$0$', r'$\frac{\pi}{3}$', r'$\frac{\pi}{2}$', r'$\frac{2\pi}{3}$', r'$\pi$'],
    #            fontsize=12)
    plt.figure(figsize=(10, 6))
    plt.plot(x, y_no, label='No-DD', marker='o', linestyle='-', color='b', linewidth=2)
    plt.plot(x, y_with, label='With-DD', marker='o', linestyle='--', color='r', linewidth=2)
    plt.title('Fidelity of q[0] with free evolution and with DD', fontsize=14)
    plt.xlabel(r'Rotation Angle ($\theta$)', fontsize=14)
    plt.ylabel('Fidelity of q[0]', fontsize=14)
    plt.legend(fontsize=12)
    plt.savefig("D:/pycharmprojects/DD_mindquantum/figure/fig4_c.png")


def draw_impact_DD_q2(prefix_path):
    y_no = []
    y_with = []
    angle = [0, '0.3', '0.5', '0.8', '1']
    for i in range(len(angle)):
        program_name = 'Rotation-' + f'{angle[i]}-3.qasm'
        new_program_path = os.path.join(prefix_path, program_name)
        df = pd.read_csv(f'{new_program_path}_all_el_fidelity.txt')
        first_value = float(df.iloc[0, 0])
        last_value = float(df.iloc[-1, 0])
        y_no.append(first_value)
        y_with.append(last_value)

    x = ['0', 'Π/3', 'Π/2', '2Π/3', 'Π']
    # x = np.array([0, np.pi / 3, np.pi / 2, 2 * np.pi / 3, np.pi])
    # plt.xticks(ticks=x, labels=[r'$0$', r'$\frac{\pi}{3}$', r'$\frac{\pi}{2}$', r'$\frac{2\pi}{3}$', r'$\pi$'],
    #            fontsize=12)
    plt.figure(figsize=(10, 6))
    plt.plot(x, y_no, label='No-DD', marker='o', linestyle='-', color='b', linewidth=2)
    plt.plot(x, y_with, label='With-DD', marker='o', linestyle='--', color='r', linewidth=2)
    plt.title('Fidelity of q[0] in the presence of crosstalk, with and without DD', fontsize=14)
    plt.xlabel(r'Rotation Angle ($\theta$)', fontsize=14)
    plt.ylabel('Fidelity of q[0]', fontsize=14)
    plt.legend(fontsize=12)
    plt.savefig("D:/pycharmprojects/DD_mindquantum/figure/fig4_f.png")


def draw_DD_combinations(prefix_path):
    y_no = []
    y_qft_dd = []
    program_name_1 = 'QFT-6-A.qasm'
    new_program_path = os.path.join(prefix_path, program_name_1)
    df = pd.read_csv(f'{new_program_path}_all_el_fidelity.txt')
    y_qft_dd = df.iloc[:, 0].values

    program_name_2 = 'BV-6.qasm'
    new_program_path = os.path.join(prefix_path, program_name_2)
    df = pd.read_csv(f'{new_program_path}_all_el_fidelity.txt')
    y_bv_dd = df.iloc[:, 0].values

    x = range(0, len(y_qft_dd))
    # x = np.array([0, np.pi / 3, np.pi / 2, 2 * np.pi / 3, np.pi])
    # plt.xticks(ticks=x, labels=[r'$0$', r'$\frac{\pi}{3}$', r'$\frac{\pi}{2}$', r'$\frac{2\pi}{3}$', r'$\pi$'],
    #            fontsize=12)
    plt.figure(figsize=(10, 6))
    plt.plot(x, y_qft_dd, label='QFT-6', marker='o', linestyle='--', color='b', linewidth=2)
    plt.plot(x, y_bv_dd, label='BV-6', marker='o', linestyle='--', color='r', linewidth=2)
    plt.title('Fidelity of QFT and BV benchmarks with all possible DD sequences', fontsize=14)
    plt.xlabel('Qubit combinations on which DD pulses are applied', fontsize=14)
    plt.ylabel('Program Fidelity', fontsize=14)
    plt.legend(fontsize=12)
    plt.savefig("D:/pycharmprojects/DD_mindquantum/figure/fig8.png")


if __name__ == '__main__':
    prefix_path = ("D:/pycharmprojects/DD_mindquantum/result/")
    # draw_impact_DD_q0(prefix_path)
    # draw_impact_DD_q2(prefix_path)
    draw_DD_combinations(prefix_path)
