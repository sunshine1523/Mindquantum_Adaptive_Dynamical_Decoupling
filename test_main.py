from mindquantum import Simulator
from mindquantum.algorithm.compiler import DAGCircuit, compile_circuit, BasicDecompose, decompose, GateReplacer, cu_decompose, euler_decompose
from mindquantum.core.circuit import Circuit
from mindquantum.core.gates import X, RX, Z, Y, S, U3, T, SWAP, Measure, CNOT, I, RZ, SX, H, BarrierGate, DepolarizingChannel, HGate
# from mindquantum.core.operators import Matrix
from mindquantum.algorithm.error_mitigation import query_single_qubit_clifford_elem
# from mindquantum.device import Quafu
from mindquantum.simulator import fidelity, decompose_stabilizer
# from mindquantum import *
from mindquantum.simulator import get_supported_simulator
import itertools
import copy
import pandas as pd
import pickle
import numpy as np
import os
import glob
pd.options.mode.chained_assignment = None  # default='warn'


def num_qubits_from_qasm(qasmfile):
    """
    Function to return the number of qubits in a program
    """
    circ = read_qasm(qasmfile)
    total = circ.n_qubits
    return total


def read_qasm(filepath, verbo=1):
    """
    Function to read a QASM into a Quantum circuit object
    """
    circ = Circuit.from_openqasm(filepath)
    # circ.summary()
    # circ = Circuit()
    if verbo:
        # print(circ)
        # list_ops = circ.size
        # print("Total Number of Operations", list_ops)
        # print('Circuit Depth: ', circ.depth)
        print('Number of Qubits in program:', circ.n_qubits)
    return circ


def recursive_compile_noise_adaptive(quantum_circs):
    """
    Function to recursively compile a list of quantum circuits
    """

    post_compile_circs = []
    for quantum_circ in quantum_circs:
        post_circs = compile_circuit(BasicDecompose(), quantum_circ)
        swap_decomposed_circ = decompose.swap_decompose(SWAP.on([0, 5]))
        compiler_swap = GateReplacer(SWAP.on([0, 5]), swap_decomposed_circ[0])
        post_circs = compile_circuit(compiler_swap, post_circs)

        U3_two_decomposed_circ = cu_decompose(U3(0, 0, np.pi/2).on(0, 5))
        compiler_U3_two = GateReplacer(U3(0, 0, np.pi/2).on(0, 5), U3_two_decomposed_circ)
        post_circs = compile_circuit(compiler_U3_two, post_circs)

        # U3 decompose
        # U3_decomposed_circ = euler_decompose(U3(0, np.pi/8, np.pi/8).on(5))
        # compiler_U3 = GateReplacer(U3(0, np.pi/8, np.pi/8).on(5), U3_decomposed_circ)
        # post_circs = compile_circuit(compiler_U3, post_circs)

        post_compile_circs.append(post_circs)

    return post_compile_circs


def base_circ_to_qasm(circuits, new_program_path, sequence_strings):
    i = 0
    path_without_extension, extension = os.path.splitext(new_program_path)
    for circ in circuits:
        base_cir_name = f"{path_without_extension}_{sequence_strings[i]}_baseline.qasm"
        circ.to_openqasm(base_cir_name)
        i += 1


def skeleton_circ_to_qasm(circuits, new_program_path, sequence_strings):
    i = 0
    path_without_extension, extension = os.path.splitext(new_program_path)
    for circ in circuits:
        skeleton_cir_name = f"{path_without_extension}_{sequence_strings[i]}_skeleton.qasm"
        circ[0].to_openqasm(skeleton_cir_name)
        i += 1


def execute_on_ideal_machine_mindquantum(circuits, shots, mode='normal'):
    """
    Function to get the histogram data of a simulator. (no noise)
    """
    counts = []

    if mode == 'normal':
        for circ in circuits:
            sim = Simulator('mqvector', circ.n_qubits)
            counts_ = sim.sampling(circ, shots=shots)
            counts.append(counts_)
            # sim.apply_circuit(circ)
            # counts.append(sim.get_qs())

    elif mode == 'dd':
        for circ in circuits:
            circ_temp_1 = Circuit()
            circ_temp_2 = Circuit()

            circ_temp_1 = circ[1]
            for qubit in range(circ_temp_1.n_qubits):
                circ_temp_1 += Measure().on(qubit)
            sim = Simulator('mqvector', circ_temp_1.n_qubits)
            counts_ = sim.sampling(circ_temp_1, shots=shots)
            most_counts_result = max(counts_.data, key=counts_.data.get)
            for i in range(circ[1].n_qubits):
                if most_counts_result[i] == '1':
                    circ_temp_2 += X.on(i)
            circ_temp_2 = circ_temp_2 + circ[2]
            # for qubit in range(circ_temp_2.n_qubits):
            #     circ_temp_2 += Measure().on(qubit)
            sim_stab = Simulator('stabilizer', circ_temp_2.n_qubits)
            # sim_stab.set_qs(final_state)  # 将第一部分的输出态作为初始态
            counts_ = sim_stab.sampling(circ_temp_2, shots=shots)
            counts.append(counts_)

    return counts


def extract_qubit_index_mindquantum(qubit_obj):
    """
    Extract the index of a qubit from a mindquantum qubit object.

    Input:
    - qubit_obj: A mindquantum qubit object

    Output:
    - The index of the qubit
    """
    return qubit_obj



def create_empty_InstructionTable(qubit_set, circuit_depth):
    """
    Create an empty instruction table.

    Input:
    - qubit_set: Set of all qubits in the circuit
    - max_time_steps(circuit_depth): Maximum number of time steps to be considered in the table

    Output:
    - An empty instruction table (IDT_Frame) initialized with empty strings
    """

    empty_IDT_Frame = {qubit: [""] * circuit_depth for qubit in qubit_set}
    return empty_IDT_Frame


def populate_InstructionTable(qubit_set, dag, empty_IDT):
    """
    Function to populate the Instruction Table (IDT) with the operations from the DAG.

    Args:
        qubit_set (list): List of qubit indices used in the DAG.
        dag (DAGCircuit): The directed acyclic graph representation of the quantum circuit.
        IDT_Frame (DataFrame): Empty Instruction Table (IDT) frame to be populated with operations.

    Returns:
        DataFrame: Populated Instruction Table (IDT) with operations from the DAG.
    """
    IDT_Frame = copy.deepcopy(empty_IDT)

    # Dictionary of all indices in the DAG to time step 0
    index_list = {ele: 0 for ele in qubit_set}

    # Iterating over all gate nodes in the DAG
    for node in dag.find_all_gate_node():
        if node.gate.name == 'X':
            # Check if there is a control qubit
            if len(node.local) > 1:
                q1 = extract_qubit_index_mindquantum(node.local[0])
                q2 = extract_qubit_index_mindquantum(node.local[1])
                # if q2 not in IDT_Frame:
                #     IDT_Frame[q2] = {}
                #     index_list[q2] = 0

                cur_index = max(index_list[q1], index_list[q2])
                # Change 'X' to 'CX' if there is a control qubit
                IDT_Frame[q1][cur_index] = f"CX ({q1})({q2})"
                IDT_Frame[q2][cur_index] = f"CX ({q1})({q2})"
                index_list[q1] = cur_index + 1
                index_list[q2] = cur_index + 1
            else:
                q1 = extract_qubit_index_mindquantum(node.local[0])
                IDT_Frame[q1][index_list[q1]] = node.gate.name
                index_list[q1] = index_list[q1] + 1

        elif node.gate.name == 'U3':
            if len(node.local) > 1:
                q1 = extract_qubit_index_mindquantum(node.local[0])
                q2 = extract_qubit_index_mindquantum(node.local[1])
                cur_index = max(index_list[q1], index_list[q2])
                # Change 'X' to 'CX' if there is a control qubit
                IDT_Frame[q1][cur_index] = f"{node.gate.name} ({node.gate.theta.const})({node.gate.phi.const})({node.gate.lamda.const})({q1})({q2})"
                IDT_Frame[q2][cur_index] = f"{node.gate.name} ({node.gate.theta.const})({node.gate.phi.const})({node.gate.lamda.const})({q1})({q2})"
                index_list[q1] = cur_index + 1
                index_list[q2] = cur_index + 1
            else:
                q1 = extract_qubit_index_mindquantum(node.local[0])
                IDT_Frame[q1][index_list[q1]] = f"{node.gate.name} ({node.gate.theta.const})({node.gate.phi.const})({node.gate.lamda.const})"
                index_list[q1] = index_list[q1] + 1

        elif node.gate.name == 'SWAP':
            q1 = extract_qubit_index_mindquantum(node.local[0])
            q2 = extract_qubit_index_mindquantum(node.local[1])
            cur_index = max(index_list[q1], index_list[q2])
            IDT_Frame[q1][cur_index] = node.gate.name
            IDT_Frame[q2][cur_index] = node.gate.name
            index_list[q1] = cur_index + 1
            index_list[q2] = cur_index + 1

        elif node.gate.name == 'CX':
            q1 = extract_qubit_index_mindquantum(node.local[0])
            q2 = extract_qubit_index_mindquantum(node.local[1])
            cur_index = max(index_list[q1], index_list[q2])
            IDT_Frame[q1][cur_index] = f"CX ({q1})({q2})"
            IDT_Frame[q2][cur_index] = f"CX ({q1})({q2})"
            index_list[q1] = cur_index + 1
            index_list[q2] = cur_index + 1

        elif node.gate.name == 'BARRIER':
            qargs_list = [extract_qubit_index_mindquantum(q) for q in node.local]
            cur_index = max(index_list[q] for q in qargs_list)
            for q in qargs_list:
                IDT_Frame[q][cur_index] = node.gate.name
                index_list[q] = cur_index + 1

        elif node.gate.name == 'RZ':
            q1 = extract_qubit_index_mindquantum(node.local[0])
            rz_param = node.gate.coeff
            IDT_Frame[q1][index_list[q1]] = f"{node.gate.name} ({rz_param})"
            index_list[q1] = index_list[q1] + 1

        elif node.gate.name == 'RX':
            q1 = extract_qubit_index_mindquantum(node.local[0])
            rx_param = node.gate.coeff
            IDT_Frame[q1][index_list[q1]] = f"{node.gate.name} ({rx_param})"
            index_list[q1] = index_list[q1] + 1

        elif node.gate.name in ['I', 'SX', 'H']:
            q1 = extract_qubit_index_mindquantum(node.local[0])
            IDT_Frame[q1][index_list[q1]] = node.gate.name
            index_list[q1] = index_list[q1] + 1

        elif node.gate.name == 'Measure':
            q1 = extract_qubit_index_mindquantum(node.local[0])
            # c1 = node.obj_qubits[1]
            IDT_Frame[q1][index_list[q1]] = node.gate.name
            index_list[q1] = index_list[q1] + 1

    return IDT_Frame


def zero_filter(df):
    """
    Function to filter out zero values (no operations) from the Instruction Table (IDT).

    Args:
        IDT_Frame (DataFrame): Instruction Table (IDT) frame with potential zero values.

    Returns:
        DataFrame: Filtered Instruction Table (IDT) with zero values removed.
    """
    # If df is a dictionary, convert it to a DataFrame
    if isinstance(df, dict):
        df = pd.DataFrame(df)

    # Remove rows with all zero values
    df = df[(df.T != 0).any()]
    # print(df)

    # Iterate over columns and remove columns with only zero and 'barrier' values
    for ele in df.columns:
        if 0 in set(df[ele]) and 'barrier' in set(df[ele]) and len(set(df[ele])) == 2:
            df.drop(columns=[ele], inplace=True)
    return df


def get_gate_length(device_properties, gate_name):
    """
    Function to get the lengths of a specific gate from the device properties.

    Args:
        device_properties (dict): Dictionary containing device gate properties.
        gate_name (str): Name of the gate to get the length for.

    Returns:
        list: List of durations for the specified gate.
    """
    lengths = []
    for gate in device_properties['gates']:
        if gate['name'] == gate_name:
            lengths.append(gate['duration'])
    return lengths


def get_all_instruction_lengths(device_properties=None):
    """
    Function to get lengths of all instructions from the device properties.

    Args:
        device_properties (dict): Dictionary containing device gate properties.

    Returns:
        tuple: Lengths of cx, x, h, id, rz, U3, and SWAP gates.
    """
    device_properties = {
        'gates': [
            {'name': 'CX', 'duration': 200},
            {'name': 'X', 'duration': 20},
            {'name': 'H', 'duration': 20},
            {'name': 'I', 'duration': 250},
            {'name': 'RZ', 'duration': 20},
            {'name': 'U3', 'duration': 20},
            {'name': 'SWAP', 'duration': 600},
            {'name': 'Y', 'duration': 20}
        ]
    }

    cx_lengths = get_gate_length(device_properties, 'CX')
    x_lengths = get_gate_length(device_properties, 'X')
    h_lengths = get_gate_length(device_properties, 'H')
    id_lengths = get_gate_length(device_properties, 'I')
    rz_lengths = get_gate_length(device_properties, 'RZ')
    u3_lengths = get_gate_length(device_properties, 'U3')
    swap_lengths = get_gate_length(device_properties, 'SWAP')
    y_lengths = get_gate_length(device_properties, 'Y')
    return cx_lengths, x_lengths, h_lengths, id_lengths, rz_lengths, u3_lengths, swap_lengths, y_lengths


def discrete_to_analog(IDT, gate_lengths):
    """
    Function to convert a discrete IDT to analog time values.

    Args:
        IDT (DataFrame): Instruction Table with discrete time steps.
        gate_lengths (dict): Dictionary containing gate lengths for each type of gate.

    Returns:
        DataFrame: IDT table with time values where operations end.
    """
    # Convert IDT to DataFrame if it is not already
    if isinstance(IDT, dict):
        IDT = pd.DataFrame(IDT)

    # initiating the time indices to t = 0
    new_time_indices = [0]

    # Initialize an empty DataFrame for the analog times
    analog_IDT = pd.DataFrame(index=IDT.index, columns=IDT.columns)
    analog_IDT = copy.deepcopy(IDT)

    # Initialize a dictionary to keep track of the current time for each qubit
    # current_time = {qubit: 0 for qubit in IDT.columns}
    current_time = 0


    # Iterate over each row (time step)
    for row in IDT.index:
        max_time_step_duration = 0
        # Iterate over each column (qubit) in the current time step
        for qubit in IDT.columns:
            gate = IDT.loc[row, qubit]
            if gate and gate != '':
                if ' ' in gate:
                    gate_name = gate.split(' ')[0]
                elif '(' in gate:
                    gate_name = gate.split(' ')[0]
                else:
                    gate_name = gate

                if gate_name in gate_lengths:
                    gate_length = gate_lengths[gate_name][0]
                else:
                    gate_length = 0  # Default to 0 if the gate length is not specified

                max_time_step_duration = max(max_time_step_duration, gate_length)

        # Update the current time for each qubit after the current time step

        current_time += max_time_step_duration
        # analog_IDT.loc[row, qubit] = f'{gate} @ {current_time[qubit]}'
        new_time_indices.append(current_time)

    # removing the t = 0 index
    new_time_indices = new_time_indices[1:]
    analog_IDT.index = new_time_indices

    return analog_IDT


def analog_IDT_to_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits, qubits_to_consider=None, mode='normal'):
    """
    Function to convert analog_IDT to MindQuantum Circuit

        Args:
        analog_IDT (DataFrame): Analog Instruction Table with time values.
        gate_lengths (dict): Dictionary containing gate lengths for each type of gate.
        qubits_in_device (int): Total number of qubits in the device.
        num_clbits (int): Total number of classical bits in the device.
        mode (str): Mode parameter to determine if dynamic decoupling (XYXY) should be applied ('normal' or 'dynamic_decoupling').

    Returns:
        Circuit: MindQuantum Circuit.
    """
    dd_modes = ['xyxy']

    barrier_length = 0
    meas_length = 0

    # IDT shape
    analog_IDT_shape = analog_IDT.shape
    # Number of rows in the analog IDT
    n_rows = analog_IDT_shape[0]
    # Number of qubits in the analog IDT
    n_qubits = analog_IDT_shape[1]
    # The analog time values
    analog_time = list(analog_IDT.index)
    # The qubits names
    qubits_in_table = list(analog_IDT.columns)

    qubit_to_measure = []

    # Initialising a new quantum circuit
    circ = Circuit()

    # Time stamps for all qubits containing the previously engaged time step
    tm = qubits_in_device * [(0, 0)]
    # Time tab for each qubit
    tab = qubits_in_device * [0]
    # Converting the analog_IDT to an array
    idt_array = analog_IDT.values

    # Adding the operations to the quantum circuit
    for ts in range(n_rows):

        ts_val = analog_time[ts]
        if ts == 0:
            diff = ts_val
        else:
            diff = ts_val - analog_time[ts - 1]

        # Collect all qubits that are currently active and find the maximum gate length
        active_qubits = []
        max_gate_length = 0
        cx_involved_qubits = []
        for idx in range(n_qubits):
            qubit_val = int(qubits_in_table[idx])
            gate_info = idt_array[ts][idx]

            if gate_info is None or gate_info == '':
                tab[qubit_val] += diff
            else:
                active_qubits.append(qubit_val)
                gate_name, params = extract_gate_params(gate_info)
                if gate_name != 'CX':
                    gate_length = gate_lengths[gate_name][0] if gate_name in gate_lengths else 0
                    max_gate_length = max(max_gate_length, gate_length)
                if gate_name == 'CX':
                    cx_involved_qubits.extend(params)
                    cx_involved_qubits = list(set(cx_involved_qubits))

        # Calculate the minimum idle time for qubits not involved in CX gates
        min_idle_time = float('inf')
        # min_idle_time = 40
        for idx in range(n_qubits):
            qubit_val = int(qubits_in_table[idx])
            if qubit_val not in cx_involved_qubits:
                idle_time = diff - max_gate_length
                min_idle_time = min(min_idle_time, idle_time)

        # Process the gates and update the time stamps
        for idx in range(n_qubits):
            qubit_val = int(qubits_in_table[idx])
            gate_info = idt_array[ts][idx]

            if gate_info is None or gate_info == '':
                # tab[qubit_val] += diff
                continue

            # gate_name, gate_time = gate_info.split(' @ ')
            gate_name, params = extract_gate_params(gate_info)

            if gate_name == 'BARRIER':
                if mode in dd_modes:
                    dd_time = tab[qubit_val]
                    for _curr_qubit in range(qubits_in_device):
                        if qubit_val != _curr_qubit:
                            circ = check_and_apply(circ, _curr_qubit, dd_time, gate_lengths, tm, mode)
                    tab[qubit_val] = 0
                tm[qubit_val] = (ts_val, ts)
                circ += BarrierGate()
            elif gate_name == 'CX' and int(params[0]) == qubit_val:
                # circ += BarrierGate()
                ###########
                # for q_noise in range(qubits_in_device):
                #     if q_noise not in cx_involved_qubits:
                #         circ += DepolarizingChannel(0.1).on(q_noise)
                ###########
                sec_qubit = int(params[1])
                involved_qubits = [qubit_val, sec_qubit]

                # Insert dynamic decoupling gates for qubits not involved in CX gate
                if mode in dd_modes:
                    for q in qubits_to_consider:
                        if q not in cx_involved_qubits:
                            if min_idle_time > 0:
                                circ = check_and_apply(circ, q, min_idle_time, gate_lengths, tm, mode)

                # Correctly update the tab and tm for qubits involved in CX gate
                tm[qubit_val] = (ts_val, ts)
                circ += X.on(qubit_val, sec_qubit)
                # circ += BarrierGate()
                tab_gate = max(diff - gate_lengths['CX'][0], 0)
                tab[qubit_val] += tab_gate
                tab[sec_qubit] += tab_gate
            # elif gate_name == 'U3' and int(params[3]) == qubit_val:
            #     if len(params) == 5:
            #         theta, phi, lamda, obj_qubit, col_qubit = params
            #         circ.u3(theta, phi, lamda, qubit_val, int(col_qubit))
            #         tab_gate = max(diff - gate_lengths['U3'][0], 0)
            #         tab[qubit_val] += tab_gate
            #         tm[qubit_val] = (ts_val, ts)
            #     elif len(params) == 4:
            #         theta, phi, lamda, obj_qubit = params
            #         circ.u3(theta, phi, lamda, qubit_val)
            #         tab_gate = max(diff - gate_lengths['U3'][0], 0)
            #         tab[qubit_val] += tab_gate
            #         tm[qubit_val] = (ts_val, ts)
            elif gate_name == 'U3':
                theta, phi, lamda = params
                circ.u3(theta, phi, lamda, qubit_val)
                tab_gate = max(diff - gate_lengths['U3'][0], 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
            elif gate_name == 'X':
                tab_gate = max(diff - gate_lengths['X'][0], 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
                circ += X.on(qubit_val)
            elif gate_name == 'RZ':
                theta_ = params[0]
                circ += RZ(theta_).on(qubit_val)
                tab_gate = max(diff - gate_lengths['RZ'][0], 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
            elif gate_name == 'RX':
                theta_ = params[0]
                circ += RX(theta_).on(qubit_val)
                tab_gate = max(diff - gate_lengths['RZ'][0], 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
            elif gate_name == 'H':
                tab_gate = max(diff - gate_lengths['H'][0], 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
                circ += H.on(qubit_val)
            elif gate_name == 'I':
                tab_gate = max(diff, 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
                if mode == 'normal' or qubits_in_device != 1:
                    circ += I.on(qubit_val)
                elif mode in dd_modes and qubits_in_device == 1:
                    dd_time = tab[qubit_val]
                    for _curr_qubit in qubits_to_consider:
                        circ = check_and_apply(circ, _curr_qubit, dd_time, gate_lengths, tm, mode)
                    tab[qubit_val] = 0
                tm[qubit_val] = (ts_val, ts)
                circ += BarrierGate()
            elif gate_name == 'Measure':
                qubit_to_measure.append(qubit_val)
                # if mode in dd_modes:
                #     dd_time = tab[qubit_val]
                #     for _curr_qubit in range(qubits_in_device):
                #         if qubit_val != _curr_qubit:
                #             circ = check_and_apply(circ, _curr_qubit, dd_time, gate_lengths, tm, mode)
                #     tm[qubit_val] = (ts_val, ts)
                # clbit = int(params[0])
    sorted_list = sorted(qubit_to_measure)
    for qubit in sorted_list:
        circ += Measure().on(qubit)

    return circ


def check_and_apply(circ, qubit, dd_time, gate_lengths, tm, mode):

    x_length = gate_lengths['X'][0]

    rz_length = gate_lengths['RZ'][0]
    y_length = gate_lengths['Y'][0]
    id_length = gate_lengths['I'][0]


    if mode == 'xyxy':
        dd_seq_length = 2 * x_length + 2 * y_length
        # the possible number of dd repetitions that can be applied
        k = int(dd_time // dd_seq_length)
        # insert barriers to prevent any optimizations
        if k >= 1:

            for i in range(k):
                circ += X.on(qubit)
                circ += Y.on(qubit)
                # circ += SX.on(qubit)
                # circ += SX.on(qubit)
                # circ += RZ(np.pi).on(qubit)
                circ += X.on(qubit)
                circ += Y.on(qubit)
                # circ += SX.on(qubit)
                # circ += SX.on(qubit)
                # circ += RZ(np.pi).on(qubit)
                # circ += BarrierGate().on(qubit)
                # circ += BarrierGate().on(obj_qubits=qubit, ctrl_qubits=None)
    return circ


def parse_param(param):
    # 替换 'π' 为 math.pi
    if 'π' in param:
        return eval(param.replace('π', 'np.pi'))
    else:
        # 直接转换为 float
        return float(param)


def extract_gate_params(gate_info):
    if '(' in gate_info:
        gate_name, params = gate_info.split(' ', 1)
        params = params.strip('()').split(')(')
        params = [parse_param(p) for p in params]
    else:
        gate_name = gate_info
        params = []
    return gate_name, params


# returns the operator norm of the difference of two unitary matrices U and V
def operator_norm(U, V):
    """
    Input: Unitary matrices U, V
    Output: The operator norm of M which is M = U-V. (which is the square root of the largest eigenvalue of MtM)
    """
    M = U - V
    MdM = np.matmul(M.conj().T, M)
    e_vals, e_vecs = np.linalg.eig(MdM)
    max_e_val = max(list(e_vals))

    return np.sqrt(max_e_val)


# 定义单比特 Clifford 群元
def generate_clifford_group(qubit):
    clifford_group = []

    # 定义基础门
    gates = [
        H,
        S,
        S.hermitian()
    ]

    for i in range(24):
        ele = query_single_qubit_clifford_elem(i)
        circ_clifford = decompose_stabilizer(ele)

        # contains_h = any(isinstance(gate, HGate) for gate in circ_clifford)
        # if not contains_h:
        #     matrix = circ_clifford.matrix()
        #     clifford_group.append((circ_clifford, matrix))
        matrix = circ_clifford.matrix()
        clifford_group.append((circ_clifford, matrix))

    return clifford_group


def get_closest_clifford_gate(gate, qubit, params=None):
    """
    Get the closest Clifford gate for a given non-Clifford gate using operator norm.

    Args:
        gate (str): The name of the non-Clifford gate.
        params (tuple): Parameters of the gate if any.

    Returns:
        function: The closest Clifford gate function.
    """
    # Define Clifford gates
    clifford_group = generate_clifford_group(qubit)  # 生成Clifford群元


    if gate == 'U3':
        theta, phi, lamda = params
        target_matrix = U3(theta, phi, lamda).matrix()

    if gate == 'RZ':
        theta_ = params[0]
        target_matrix = RZ(theta_).matrix()

    if gate == 'RX':
        theta_ = params[0]
        target_matrix = RX(theta_).matrix()

    # all single qubit clifford gates
    clifford_gates = []
    closest_gate = None
    min_norm = float('inf')
    for circ, matrix in clifford_group:
        norm = operator_norm(target_matrix, matrix)
        if norm < min_norm:
            min_norm = norm
            closest_gate = circ

    for gate_ in closest_gate:
        closest_circ = Circuit() + gate_.on(qubit)

    return closest_circ


def analog_IDT_to_skeleton_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits, qubits_to_consider=None, mode='normal'):
    """
    Function to convert analog_IDT to MindQuantum Skeleton Circuit
    Generate a seed Clifford dummy circuit (SDC) based on the given analog instruction dependency table (IDT).

        Args:
        analog_IDT (DataFrame): Analog Instruction Table with time values.
        gate_lengths (dict): Dictionary containing gate lengths for each type of gate.
        qubits_in_device (int): Total number of qubits in the device.
        num_clbits (int): Total number of classical bits in the device.
        qubits_to_consider (list): List of qubits to consider for DD application.
        mode (str): Mode parameter to determine if dynamic decoupling (XYXY) should be applied ('normal' or 'dynamic_decoupling').

    Returns:
        Circuit: The generated seed Clifford dummy MindQuantum circuit (SDC).
    """
    dd_modes = ['xyxy']

    # Getting the various gate lengths:
    cx_lengths = gate_lengths['CX']
    id_lengths = gate_lengths['I']
    sx_lengths = gate_lengths['H']
    rz_lengths = gate_lengths['RZ']
    x_lengths = gate_lengths['X']
    u3_lengths = gate_lengths['U3']
    swap_lengths = gate_lengths['SWAP']


    barrier_length = 0
    meas_length = 0

    # IDT shape
    analog_IDT_shape = analog_IDT.shape
    # Number of rows in the analog IDT
    n_rows = analog_IDT_shape[0]
    # Number of qubits in the analog IDT
    n_qubits = analog_IDT_shape[1]
    # The analog time values
    analog_time = list(analog_IDT.index)
    # The qubits names
    qubits_in_table = list(analog_IDT.columns)

    qubit_to_measure = []

    # Initialising a new quantum circuit
    circ = Circuit()
    circ_1 = Circuit()
    circ_2 = Circuit()

    # Time stamps for all qubits containing the previously engaged time step
    tm = qubits_in_device * [(0, 0)]
    # Time tab for each qubit
    tab = qubits_in_device * [0]
    # Converting the analog_IDT to an array
    idt_array = analog_IDT.values

    # Adding the operations to the quantum circuit
    for ts in range(n_rows):

        ts_val = analog_time[ts]
        if ts == 0:
            diff = ts_val
        else:
            diff = ts_val - analog_time[ts - 1]

        # Collect all qubits that are currently active and find the maximum gate length
        active_qubits = []
        max_gate_length = 0
        cx_involved_qubits = []
        for idx in range(n_qubits):
            qubit_val = int(qubits_in_table[idx])
            gate_info = idt_array[ts][idx]

            if gate_info is None or gate_info == '':
                tab[qubit_val] += diff
            else:
                active_qubits.append(qubit_val)
                gate_name, params = extract_gate_params(gate_info)
                if gate_name != 'CX':
                    gate_length = gate_lengths[gate_name][0] if gate_name in gate_lengths else 0
                    max_gate_length = max(max_gate_length, gate_length)
                if gate_name == 'CX':
                    cx_involved_qubits.extend(params)
                    cx_involved_qubits = list(set(cx_involved_qubits))

        # Calculate the minimum idle time for qubits not involved in CX gates
        min_idle_time = float('inf')
        # min_idle_time = 40
        for idx in range(n_qubits):
            qubit_val = int(qubits_in_table[idx])
            if qubit_val not in cx_involved_qubits:
                idle_time = diff - max_gate_length
                min_idle_time = min(min_idle_time, idle_time)

        # Process the gates and update the time stamps
        for idx in range(n_qubits):
            qubit_val = int(qubits_in_table[idx])
            gate_info = idt_array[ts][idx]

            if gate_info is None or gate_info == '':
                # tab[qubit_val] += diff
                continue

            # gate_name, gate_time = gate_info.split(' @ ')
            gate_name, params = extract_gate_params(gate_info)

            if gate_name == 'BARRIER':
                if mode in dd_modes:
                    dd_time = tab[qubit_val]
                    for _curr_qubit in range(qubits_in_device):
                        if qubit_val != _curr_qubit:
                            if ts >= 1:
                                circ_2 = check_and_apply(circ_2, _curr_qubit, dd_time, gate_lengths, tm, mode)
                                circ_2 += BarrierGate()
                            else:
                                circ_1 = check_and_apply(circ_1, _curr_qubit, dd_time, gate_lengths, tm, mode)
                                circ_1 += BarrierGate()
                    tab[qubit_val] = 0
                tm[qubit_val] = (ts_val, ts)

            elif gate_name == 'CX' and int(params[0]) == qubit_val:
                # circ += BarrierGate()
                ########
                # for q_noise in range(qubits_in_device):
                #     if q_noise not in cx_involved_qubits:
                #         circ += DepolarizingChannel(0.1).on(q_noise)
                ########
                sec_qubit = int(params[1])
                involved_qubits = [qubit_val, sec_qubit]

                # Insert dynamic decoupling gates for qubits not involved in CX gate
                if ts >= 1:
                    if mode in dd_modes:
                        for q in qubits_to_consider:
                            if q not in cx_involved_qubits:
                                if min_idle_time > 0:
                                    circ_2 = check_and_apply(circ_2, q, min_idle_time, gate_lengths, tm, mode)
                    circ_2 += X.on(qubit_val, sec_qubit)
                    # circ_2 += BarrierGate()
                elif ts < 1:
                    if mode in dd_modes:
                        for q in qubits_to_consider:
                            if q not in cx_involved_qubits:
                                if min_idle_time > 0:
                                    circ_1 = check_and_apply(circ_1, q, min_idle_time, gate_lengths, tm, mode)
                    circ_1 += X.on(qubit_val, sec_qubit)
                    # circ_1 += BarrierGate()

                # Correctly update the tab and tm for qubits involved in CX gate
                tm[qubit_val] = (ts_val, ts)

                tab_gate = max(diff - gate_lengths['CX'][0], 0)
                tab[qubit_val] += tab_gate
                tab[sec_qubit] += tab_gate
            elif gate_name == 'U3':
                if len(params) == 3 and ts >= 1:
                    closest_gate = get_closest_clifford_gate(gate_name, qubit_val, params)
                    circ_2 += closest_gate
                    tab_gate = max(diff - gate_lengths['U3'][0], 0)
                    tab[qubit_val] += tab_gate
                    tm[qubit_val] = (ts_val, ts)
                elif len(params) == 3 and ts < 1:
                    theta, phi, lamda = params
                    circ_1.u3(theta, phi, lamda, qubit_val)
                    tab_gate = max(diff - gate_lengths['U3'][0], 0)
                    tab[qubit_val] += tab_gate
                    tm[qubit_val] = (ts_val, ts)

            elif gate_name == 'X':
                tab_gate = max(diff - gate_lengths['X'][0], 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
                if ts >= 1:
                    circ_2 += X.on(qubit_val)
                elif ts < 1:
                    circ_1 += X.on(qubit_val)
            elif gate_name == 'RZ':
                if ts >= 1:
                    closest_gate = get_closest_clifford_gate(gate_name, qubit_val, params)
                    circ_2 += closest_gate
                    tab_gate = max(diff - gate_lengths['RZ'][0], 0)
                    tab[qubit_val] += tab_gate
                    tm[qubit_val] = (ts_val, ts)
                elif ts < 1:
                    theta_ = params[0]
                    circ_1 += RZ(theta_).on(qubit_val)
                    tab_gate = max(diff - gate_lengths['RZ'][0], 0)
                    tab[qubit_val] += tab_gate
                    tm[qubit_val] = (ts_val, ts)

            elif gate_name == 'RX':
                if ts >= 1:
                    closest_gate = get_closest_clifford_gate(gate_name, qubit_val, params)
                    circ_2 += closest_gate
                    tab_gate = max(diff - gate_lengths['RZ'][0], 0)
                    tab[qubit_val] += tab_gate
                    tm[qubit_val] = (ts_val, ts)
                elif ts < 1:
                    theta_ = params[0]
                    circ_1 += RX(theta_).on(qubit_val)
                    tab_gate = max(diff - gate_lengths['RZ'][0], 0)
                    tab[qubit_val] += tab_gate
                    tm[qubit_val] = (ts_val, ts)

            elif gate_name == 'H':
                tab_gate = max(diff - gate_lengths['H'][0], 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
                if ts >= 1:
                    circ_2 += H.on(qubit_val)
                elif ts < 1:
                    circ_1 += H.on(qubit_val)

            elif gate_name == 'I':
                tab_gate = max(diff, 0)
                tab[qubit_val] += tab_gate
                tm[qubit_val] = (ts_val, ts)
                if mode == 'normal' or qubits_in_device != 1:
                    if ts >= 1:
                        circ_2 += I.on(qubit_val)
                    elif ts < 1:
                        circ_1 += I.on(qubit_val)
                elif mode in dd_modes and qubits_in_device == 1:
                    dd_time = tab[qubit_val]
                    for _curr_qubit in qubits_to_consider:
                        if ts >= 1:
                            circ_2 = check_and_apply(circ_2, _curr_qubit, dd_time, gate_lengths, tm, mode)
                            circ_2 += BarrierGate()
                        elif ts < 1:
                            circ_1 = check_and_apply(circ_1, _curr_qubit, dd_time, gate_lengths, tm, mode)
                            circ_1 += BarrierGate()
                    tab[qubit_val] = 0
                tm[qubit_val] = (ts_val, ts)

            elif gate_name == 'Measure':
                qubit_to_measure.append(qubit_val)
    sorted_list = sorted(qubit_to_measure)
    for qubit in sorted_list:
        circ_2 += Measure().on(qubit)
    circ = circ_1 + circ_2

    return circ, circ_1, circ_2


def gather_all_gate_counts(circuit):
    """
    Function to gather important gate counts
    """
    op_counts = {}
    for op in circuit:
        op_name = str(op).split()[0]
        if op_name not in op_counts:
            op_counts[op_name] = 0
        op_counts[op_name] += 1
    return op_counts


def generate_sequence_id_from_combination(combo, sequence_length, rename_list):
    """
    Function to generate sequence ID from combination
    """
    bitstring = [0 for _ in range(sequence_length)]
    for i in combo:
        for remap_entry in rename_list:
            if i == remap_entry[0]:
                bitstring[remap_entry[1]] = 1
                break
    bitstring.reverse()
    sequence_string = ''.join(str(bit) for bit in bitstring)
    sequence_id = convert_key_to_decimal(sequence_string, len(sequence_string))
    return sequence_string, sequence_id


def convert_key_to_decimal(string, width):
    """
    Function to convert a key to decimal
    """
    power = width-1
    dec_key = 0
    for c in string: # go through every character
        dec_key = dec_key + np.power(2, power)*int(c)
        power = power - 1
    return dec_key


def total_variation_distance(P, Q):
    """
    Calculate the Total Variation Distance (TVD) between two probability distributions P and Q.

    Args:
        P (array-like): Ideal probability distribution.
        Q (array-like): Real experiment's probability distribution.

    Returns:
        float: Total Variation Distance.
    """
    # Get all possible quantum states
    all_keys = set(P.keys()).union(set(Q.keys()))

    # Normalized probability distribution
    norm_dist1 = normalize_distribution(P)
    norm_dist2 = normalize_distribution(Q)

    # Calculate the tvd
    tvd = 0
    for key in all_keys:
        p1 = norm_dist1.get(key, 0.0)
        p2 = norm_dist2.get(key, 0.0)
        tvd += abs(p1 - p2)

    return tvd / 2.0


def normalize_distribution(distribution):
    total_count = sum(distribution.values())
    return {key: value / total_count for key, value in distribution.items()}


def fig_4_rotation_circuit(theta, qubit):
    circ = Circuit()
    circ += RZ(theta)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += I.on(qubit)
    circ += RZ(-theta)
    return circ


def run_all_experiments(program, new_program_path):
    # Gather program name for metadata
    program_str = program[program.find('evaluation') + 11: program.find('.qasm')]
    print('Program ', program_str)

    # Params
    shots = 8192
    repeats = 2
    program_qubits = num_qubits_from_qasm(program)
    if program_qubits > 8:
        repeats = 4

    # Indices of qubits in the device
    qubits = list(range(program_qubits))
    if len(qubits) > 7:
        max_circuits_per_batch = 600
    else:
        max_circuits_per_batch = 75

    all_circuits = []
    all_gate_counts = []
    all_el_fidelity = []

    all_skeleton_circuits = []
    all_skeleton_gate_counts = []
    all_skeleton_el_fidelity = []

    # Read the qasm and generate the quantum circuit
    qc = read_qasm(program)

    # fig4
    # qc = fig_4_rotation_circuit(0, 0)

    # Execute on ideal simulator
    original_counts = execute_on_ideal_machine_mindquantum([qc], int(shots * repeats), mode='normal')

    # Compile
    qc_out = recursive_compile_noise_adaptive([qc])
    qc_out = qc_out[0]
    cir_name = f"{new_program_path}_original.svg"
    qc_out.svg().to_file(cir_name)
    # print(qc_out)
    # Circuit depth
    circuit_depth = DAGCircuit(qc_out).depth()

    # Total qubit capacity of backend
    qubits_in_device = program_qubits

    # Total number of classical bits used in the circuit
    num_clbits = 0

    # Convert the circuit to a directed Acyclic Graph (DAG), and create and populate the instruction table
    # Converting circuit to dag
    dag = DAGCircuit(qc_out)
    print(dag.find_all_gate_node())

    # Get the qubit indices from the DAG
    # qubit_set = get_qubit_set(dag)
    qubit_set = qubits
    # Create a skeletal instruction table
    IDT_Frame = create_empty_InstructionTable(qubit_set=qubit_set, circuit_depth=circuit_depth + 10)
    IDT_Frame_p = populate_InstructionTable(qubit_set, dag, IDT_Frame)
    # print(IDT_Frame_p)

    # Apply zero filter to the created qubit evolution timestamp table
    IDT = zero_filter(IDT_Frame_p)

    # Determine the gate lengths and capture them in a dictionary
    # Dictionary containing the execution time of the gates
    cx_lengths, x_lengths, h_lengths, id_lengths, rz_lengths, u3_lengths, swap_lengths, y_lengths \
        = get_all_instruction_lengths()
    gate_lengths = {'CX': cx_lengths, 'H': h_lengths, 'I': id_lengths, 'RZ': rz_lengths, 'X': x_lengths,
                    'U3': u3_lengths, 'SWAP': swap_lengths, 'Y': y_lengths}
    print(gate_lengths)
    # IDT.to_csv('IDT_Frame.csv', index=False)
    # print(IDT)

    # Analog Instruction dependency table, convert a discrete IDT to an analog IDT
    analog_IDT = discrete_to_analog(IDT, gate_lengths)
    # IDT_name = f"{new_program_path}_analog_IDT_Frame.csv"
    # analog_IDT.to_csv(IDT_name, index=False)
    # print(analog_IDT.index)

    # Baseline circuit without DD
    total_shots = int(repeats * shots)
    baseline_circ = analog_IDT_to_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits=0,
                                                   qubits_to_consider=range(qubits_in_device), mode='normal')
    # print(baseline_circ)
    baseline_circ.summary()
    base_cir_name = f"{new_program_path}_baseline.svg"
    baseline_circ.svg().to_file(base_cir_name)
    baseline_counts = execute_on_ideal_machine_mindquantum([baseline_circ], total_shots, mode='normal')

    #  test
    test_dd_circ = analog_IDT_to_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits=0,
                                                  qubits_to_consider=range(qubits_in_device), mode='xyxy')
    # print(test_dd_circ)
    test_dd_circ.summary()
    dd_cir_name = f"{new_program_path}_baseline_dd.svg"
    test_dd_circ.svg().to_file(dd_cir_name)
    # test_dd_counts = execute_on_ideal_machine_mindquantum([test_dd_circ], total_shots)

    all_circuits.append(baseline_circ)
    baseline_ops = gather_all_gate_counts(baseline_circ)
    all_gate_counts.append(baseline_ops)

    # all_circuits.append(test_dd_circ)
    # test_dd_ops = gather_all_gate_counts(test_dd_circ)
    # all_gate_counts.append(test_dd_ops)

    # Skeleton circuit without DD
    skeleton_circ = analog_IDT_to_skeleton_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits=0,
                                                            qubits_to_consider=range(qubits_in_device), mode='normal')
    skeleton_cir_name = f"{new_program_path}_skeleton.svg"
    skeleton_circ[0].svg().to_file(skeleton_cir_name)
    # skeleton_cir_name = f"{new_program_path}_skeleton_2.svg"
    # skeleton_circ[2].svg().to_file(skeleton_cir_name)
    # skeleton_circ_counts = execute_on_ideal_machine_mindquantum([skeleton_circ], total_shots, mode='dd')
    all_skeleton_circuits.append(skeleton_circ)
    skeleton_ops = gather_all_gate_counts(skeleton_circ[0])
    all_skeleton_gate_counts.append(skeleton_ops)

    # Find all possible DD combinations
    # all combinations is a list of all possible combinations of qubits that need to be considered for DD application
    qb = [int(i) for i in analog_IDT.columns]
    all_combinations = []
    rename_table = [(qb[i], i) for i in range(len(qb))]

    sequence_strings, sequence_ids = [], []
    for r in range(len(qb) + 1):
        combinations_object = itertools.combinations(qb, r)
        comb_list = list(combinations_object)
        all_combinations += comb_list
        for curr_combo in comb_list:
            seq_str, seq_id = generate_sequence_id_from_combination(curr_combo, len(qb), rename_table)
            sequence_strings.append(seq_str)
            sequence_ids.append(seq_id)
    # Removing the first combination (DD on none) since it has already been added
    all_combinations = all_combinations[1:]

    print('Generating all DD sequences for baseline circuit')
    for el in all_combinations:
        # Creating the circuit for particular DD combination -- XYXY
        analog_IDT = discrete_to_analog(IDT, gate_lengths)
        circ = analog_IDT_to_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits,
                                              qubits_to_consider=list(el), mode='xyxy')
        all_circuits.append(circ)
        op_dicts = gather_all_gate_counts(circ)
        all_gate_counts.append(op_dicts)

        # # Skeleton circuit for same DD combination - XYXY
        # circ = analog_IDT_to_skeleton_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits,
        #                                                qubits_to_consider=list(el), mode='xyxy')
        # all_circuits.append(circ)
        # op_dicts = gather_all_gate_counts(circ)
        # all_gate_counts.append(op_dicts)

        all_gate_counts_txt = pd.DataFrame(all_gate_counts)
        all_gate_counts_txt.to_csv(f"{new_program_path}_all_baseline_gate_counts.txt", index=False)

    print('Generating all DD sequences for skeleton circuit')
    for el in all_combinations:
        # Creating the circuit for particular DD combination -- XYXY
        analog_IDT = discrete_to_analog(IDT, gate_lengths)
        # circ = analog_IDT_to_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits,
        #                                       qubits_to_consider=list(el), mode='xyxy')
        # all_circuits.append(circ)
        # op_dicts = gather_all_gate_counts(circ)
        # all_gate_counts.append(op_dicts)

        # Skeleton circuit for same DD combination - XYXY
        circ = analog_IDT_to_skeleton_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits,
                                                       qubits_to_consider=list(el), mode='xyxy')
        all_skeleton_circuits.append(circ)
        op_dicts = gather_all_gate_counts(circ[0])
        all_skeleton_gate_counts.append(op_dicts)

        all_skeleton_gate_counts_txt = pd.DataFrame(all_skeleton_gate_counts)
        all_skeleton_gate_counts_txt.to_csv(f"{new_program_path}_all_skeleton_gate_counts.txt", index=False)

    base_circ_to_qasm(all_circuits, new_program_path, sequence_strings)
    skeleton_circ_to_qasm(all_skeleton_circuits, new_program_path, sequence_strings)


    print('Real Machine Simulation Step for baseline circ')
    counts_vector = execute_on_ideal_machine_mindquantum(
        all_circuits, shots=int(shots * repeats), mode='normal')

    counts_vector_txt = pd.DataFrame(counts_vector)
    counts_vector_txt.to_csv(f"{new_program_path}_counts_vector.txt", index=False)

    for el_count in counts_vector:
        fide = 1 - total_variation_distance(original_counts[0].data, el_count.data)
        all_el_fidelity.append(fide)
    all_el_fidelity_txt = pd.DataFrame(all_el_fidelity)
    all_el_fidelity_txt.to_csv(f'{new_program_path}_all_el_fidelity.txt', index=False)

    print('Real Machine Simulation Step for skeleton circ')
    counts_vector_skeleton = execute_on_ideal_machine_mindquantum(
        all_skeleton_circuits, shots=int(shots * repeats), mode='dd')

    counts_vector_skeleton_txt = pd.DataFrame(counts_vector_skeleton)
    counts_vector_skeleton_txt.to_csv(f'{new_program_path}_counts_vector_skeleton.txt', index=False)

    for el_count in counts_vector_skeleton:
        fide = 1 - total_variation_distance(original_counts[0].data, el_count.data)
        all_skeleton_el_fidelity.append(fide)
    all_skeleton_el_fidelity_txt = pd.DataFrame(all_skeleton_el_fidelity)
    all_skeleton_el_fidelity_txt.to_csv(f'{new_program_path}_all_skeleton_el_fidelity.txt', index=False)


    print('Readjusting All Dictionaries')
    data_dictionary = {
        'program_name': program_str,
        'post_compile_depth': circuit_depth,
        'ideal_counts_baseline': original_counts[0],
        'ideal_counts_skeleton': counts_vector_skeleton[0],
        'all_dd_combinations': all_combinations,
        'baseline_xyxy': {},
        'skeleton_xyxy': {}
    }

    data_dictionary['baseline_xyxy'][0] = {'Sequence_id': sequence_ids[0], 'Sequence ': sequence_strings[0],
                                           'counts': counts_vector[0], 'gate_cost': baseline_ops,
                                           'fidelity': all_el_fidelity[0]}
    data_dictionary['skeleton_xyxy'][0] = {'Sequence_id': sequence_ids[0], 'Sequence ': sequence_strings[0],
                                           'counts': counts_vector_skeleton[0], 'gate_cost': skeleton_ops,
                                           'fidelity': all_skeleton_el_fidelity[0]}

    base_index = 0
    for dd_combination_id in range(1, len(all_combinations)+1):
        data_dictionary['baseline_xyxy'][dd_combination_id] = {'Sequence_id': sequence_ids[dd_combination_id],
                                                               'Sequence ': sequence_strings[dd_combination_id],
                                                               'counts': counts_vector[dd_combination_id],
                                                               'gate_cost': all_gate_counts[dd_combination_id],
                                                               'fidelity': all_el_fidelity[dd_combination_id]}
        data_dictionary['skeleton_xyxy'][dd_combination_id] = {'Sequence_id': sequence_ids[dd_combination_id],
                                                               'Sequence ': sequence_strings[dd_combination_id],
                                                               'counts': counts_vector_skeleton[dd_combination_id],
                                                               'gate_cost': all_skeleton_gate_counts[dd_combination_id],
                                                               'fidelity': all_skeleton_el_fidelity[dd_combination_id]}

    return data_dictionary

if __name__ == '__main__':
    prefix_path = ("D:/pycharmprojects/DD_mindquantum/benchmarks/")
    filelist = glob.glob(prefix_path + '*.qasm')

    for program in filelist:
        path, program_name = os.path.split(program)
        new_path = 'D:/pycharmprojects/DD_mindquantum/result/'
        new_program_path = os.path.join(new_path, program_name)
        data_dictionary = run_all_experiments(program, new_program_path)
        # save data_dictionary
        program_name_without_ext = os.path.splitext(program_name)[0]
        pkl_file_name = f"{program_name_without_ext}_dictionary.pkl"
        pkl_file_path = os.path.join(new_path, pkl_file_name)
        # pkl_compatible_dict = {key: value for key, value in data_dictionary.items() if
        #                         isinstance(value, (str, int, float, list, dict))}
        with open(pkl_file_path, 'wb') as file:
            pickle.dump(data_dictionary, file)
        # df = pd.DataFrame(data_dictionary)
        # filename = f"{new_program_path}_data_dictionary.xlsx"
        # df.to_excel(filename, index=False)
