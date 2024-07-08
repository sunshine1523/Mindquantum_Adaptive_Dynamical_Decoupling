from mindquantum import Circuit, Simulator
from mindquantum.core import gates as G
import itertools
import copy
import pandas as pd
import numpy as np
pd.options.mode.chained_assignment = None  # default='warn'


def num_qubits_from_qasm(qasmfile):
    """
    Function to return the number of qubits in a program
    """
    circ = read_qasm(qasmfile)
    total = circ.n_qubits
    return total


def read_qasm(filepath, verbo=0):
    """
    Function to read a QASM into a Quantum circuit object
    """
    circ = Circuit()
    circ.from_openqasm_file(filepath)
    if verbo:
        print(circ)
        list_ops = circ.size
        print("Total Number of Operations", list_ops)
        print('Circuit Depth: ', circ.depth)
        print('Number of Qubits in program:', circ.n_qubits)
    return circ


def recursive_compile_noise_adaptive(quantum_circs):
    """
    Function to recursively compile a list of quantum circuits
    """
    post_compile_circs, post_compile_cx_counts, post_compile_op_counts = [], [], []
    for quantum_circ in quantum_circs:
        post_compile_circs.append(quantum_circ)
        post_compile_cx_counts.append(quantum_circ.n_cx_gates)
        post_compile_op_counts.append(quantum_circ.n_ops)
    return post_compile_circs


def execute_on_ideal_machine_mindquantum(circuits, shots):
    """
    Function to get the histogram data of a simulator. (no noise)
    """
    counts = []
    for circ in circuits:
        sim = Simulator('mqvector', circ.n_qubits)
        result = sim.sampling(shots)
        counts.append(result.get_counts())
    return counts


def create_empty_InstructionTable(qubit_set, circuit_depth):
    """
    Args:
    """
    # To every qubit, assigning a list of zeros which has length equal to the circuit depth
    # This is to keep track of the operations acting on the qubit as the circuit progresses
    IDT_dict = {str(ele): [0] * circuit_depth for ele in qubit_set}
    IDT_Frame = pd.DataFrame(IDT_dict)
    return IDT_Frame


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

    return IDT_Frame


def zero_filter(df):
    """
    Function to filter out zero values (no operations) from the Instruction Table (IDT).

    Args:
        IDT_Frame (DataFrame): Instruction Table (IDT) frame with potential zero values.

    Returns:
        DataFrame: Filtered Instruction Table (IDT) with zero values removed.
    """
    df = df[(df.T != 0).any()]
    for ele in df.columns:
        if 0 in set(df[ele]) and 'barrier' in set(df[ele]) and len(set(df[ele]))==2:
            del df[ele]
    return df


def get_gate_length(device_properties, gate_name):
    """
    Function
    """
    lengths = []
    for gate in device_properties['gates']:
        if gate['name'] == gate_name:
            lengths.append(gate['duration'])
    return lengths


def get_all_instruction_lengths(device_properties):
    """
    Function
    """
    cx_lengths = get_gate_length(device_properties, 'cx')
    x_lengths = get_gate_length(device_properties, 'x')
    sx_lengths = get_gate_length(device_properties, 'sx')
    id_lengths = get_gate_length(device_properties, 'id')
    rz_lengths = get_gate_length(device_properties, 'rz')
    return cx_lengths, x_lengths, sx_lengths, id_lengths, rz_lengths


def discrete_to_analog(IDT, gate_lengths):
    """
    Function to convert a discrete IDT to an analog IDT
    """
    IDT_new = copy.deepcopy(IDT)

    return IDT_new


def analog_IDT_to_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits, mode='normal'):
    """
    Function to convert analog_IDT to MindQuantum Circuit
    """
    circ = Circuit()
    # Convert analog_IDT to MindQuantum Circuit

    return circ


def analog_IDT_to_skeleton_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits, mode='normal'):
    """
    Function to convert analog_IDT to MindQuantum Skeleton Circuit
    """
    circ = Circuit()
    # Convert analog_IDT to MindQuantum Skeleton Circuit

    return circ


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


def run_all_experiments(program):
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

    # Read the qasm and generate the quantum circuit
    qc = read_qasm(program)

    # Execute on ideal simulator
    original_counts = execute_on_ideal_machine_mindquantum([qc], int(shots * repeats))

    # Compile
    qc_out = recursive_compile_noise_adaptive(qc)
    qc_out = qc_out[0]
    # Circuit depth
    circuit_depth = qc_out.depth()

    # Total qubit capacity of backend
    qubits_in_device = program_qubits

    # Total number of classical bits used in the circuit
    num_clbits = qc_out.num_clbits

    # Convert the circuit to a directed Acyclic Graph (DAG), and create and populate the instruction table
    # Converting circuit to dag
    dag = circuit_to_dag(qc_out)
    # Get the qubit indices from the DAG
    qubit_set = get_qubit_set(dag)
    # Create a skeletal instruction table
    IDT_Frame = create_empty_InstructionTable(qubit_set=qubit_set, circuit_depth=circuit_depth + 10)
    IDT_Frame_p = populate_InstructionTable(qubit_set, dag, IDT_Frame)
    # Apply zero filter to the created qubit evolution timestamp table
    IDT = zero_filter(IDT_Frame_p)

    # Determine the gate lengths and capture them in a dictionary
    # Dictionary containing the execution time of the gates
    cx_lengths, x_lengths, sx_lengths, id_lengths, rz_lengths = get_all_instruction_lengths()
    gate_lengths = {'cx': cx_lengths, 'sx': sx_lengths, 'id': id_lengths, 'rz': rz_lengths, 'x': x_lengths}

    # Analog Instruction dependency table, convert a discrete IDT to an analog IDT
    analog_IDT = discrete_to_analog(IDT, gate_lengths)

    # Baseline circuit without DD
    total_shots = int(repeats * shots)
    baseline_circ = analog_IDT_to_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits,
                                                   mode='normal')
    baseline_counts = execute_on_ideal_machine_mindquantum([baseline_circ], total_shots)
    all_circuits.append(baseline_circ)
    baseline_ops = gather_all_gate_counts(baseline_circ)
    all_gate_counts.append(baseline_ops)

    # Skeleton circuit without DD
    skeleton_circ = analog_IDT_to_skeleton_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits,
                                                            mode='normal')
    skeleton_circ_counts = execute_on_ideal_machine_mindquantum([skeleton_circ], total_shots)
    all_circuits.append(skeleton_circ)
    skeleton_ops = gather_all_gate_counts(skeleton_circ)
    all_gate_counts.append(skeleton_ops)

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

    print('Generating all DD sequences')
    for el in all_combinations:
        # Creating the circuit for particular DD combination -- XYXY
        analog_IDT = discrete_to_analog(IDT, gate_lengths)
        circ = analog_IDT_to_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits,
                                              mode='xyxy')
        all_circuits.append(circ)
        op_dicts = gather_all_gate_counts(circ)
        all_gate_counts.append(op_dicts)

        # Skeleton circuit for same DD combination - XYXY
        circ = analog_IDT_to_skeleton_circ_mindquantum(analog_IDT, gate_lengths, qubits_in_device, num_clbits,
                                                       mode='xyxy')
        all_circuits.append(circ)
        op_dicts = gather_all_gate_counts(circ)
        all_gate_counts.append(op_dicts)

    print('Real Machine Simulation Step')
    counts_vector = execute_on_ideal_machine_mindquantum(
        all_circuits, shots=shots)

    print('Readjusting All Dictionaries')
    data_dictionary = {
        'program_name': program_str,
        'post_compile_depth': circuit_depth,
        'ideal_counts_baseline': original_counts[0],
        'ideal_counts_skeleton': skeleton_circ_counts[0],
        'all_dd_combinations': all_combinations,
        'original_xyxy': {},
        'skeleton_xyxy': {}
    }

    data_dictionary['original_xyxy'][0] = {'Sequence_id': sequence_ids[0], 'Sequence ': sequence_strings[0],
                                           'counts': counts_vector[0], 'gate_cost': all_gate_counts[0]}
    data_dictionary['skeleton_xyxy'][0] = {'Sequence_id': sequence_ids[0], 'Sequence ': sequence_strings[0],
                                           'counts': counts_vector[1], 'gate_cost': all_gate_counts[1]}

    base_index = 2
    for dd_combination_id in range(1, len(all_combinations) + 1):
        data_dictionary['original_xyxy'][dd_combination_id] = {'Sequence_id': sequence_ids[dd_combination_id],
                                                               'Sequence ': sequence_strings[dd_combination_id],
                                                               'counts': counts_vector[base_index],
                                                               'gate_cost': all_gate_counts[base_index]}
        data_dictionary['skeleton_xyxy'][dd_combination_id] = {'Sequence_id': sequence_ids[dd_combination_id],
                                                               'Sequence ': sequence_strings[dd_combination_id],
                                                               'counts': counts_vector[base_index + 1],
                                                               'gate_cost': all_gate_counts[base_index + 1]}

        base_index += 2

    return data_dictionary, all_circuits


