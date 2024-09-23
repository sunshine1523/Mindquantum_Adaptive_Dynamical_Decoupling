"""
Main module for executing quantum circuit experiments with Dynamical Decoupling (DD) applied.
This script orchestrates the flow of operations, invoking relevant utilities from other modules.
"""
import os
import glob
import pandas as pd
from mindquantum.algorithm.compiler import DAGCircuit
from scripts import QuantumCircuitManager
from scripts import DDManager
pd.options.mode.chained_assignment = None  # default='warn'

def run_all_experiments(program, new_program_path):
    """
    Execute all experiments on the given program and save results.

    Args:
        program: The program or circuit to be executed in the experiments.
        new_program_path: The file path where the results of the program will be saved.

    Returns:
        dict: A dictionary containing data from all experiments.
    """
    # Gather program name for metadata
    program_str = program[program.find('evaluation') + 11: program.find('.qasm')]
    print('Program ', program_str)
    # Params
    shots = 8192
    repeats = 2
    circ_prep = QuantumCircuitManager(program, new_program_path)
    # Total qubit capacity of backend
    program_qubits = circ_prep.num_qubits_from_qasm()
    if program_qubits > 8:
        repeats = 4
    # Compile
    qc_out = circ_prep.recursive_compile_noise_adaptive([circ_prep.read_qasm(program)])
    qc_out = qc_out[0]
    # Circuit depth
    circuit_depth = DAGCircuit(qc_out).depth()
    # Convert the circuit to a DAG, and create and populate the instruction table
    # Converting circuit to dag
    dag = DAGCircuit(qc_out)
    print(dag.topological_sort())
    # Get the qubit indices from the DAG
    qubit_set = list(range(program_qubits))
    # Create a skeletal instruction table
    empty_frame = circ_prep.create_instruction_table(qubit_set, circuit_depth+10)
    p_frame = circ_prep.populate_instruction_table(qubit_set, dag, empty_frame)
    # print(IDT_Frame_p)
    # Apply zero filter to the created qubit evolution timestamp table
    discrete_frame = circ_prep.zero_filter(p_frame)
    # Determine the gate lengths and capture them in a dictionary
    # Dictionary containing the execution time of the gates
    cx_lengths, x_lengths, h_lengths, id_lengths, rz_lengths, u3_lengths, y_lengths \
        = circ_prep.get_all_instruction_lengths()
    gate_lengths = {'CX': cx_lengths, 'H': h_lengths, 'I': id_lengths,
                    'RZ': rz_lengths, 'X': x_lengths,
                    'U3': u3_lengths, 'Y': y_lengths}
    # IDT.to_csv('IDT_Frame.csv', index=False)
    # print(IDT)
    # Analog Instruction dependency table, convert a discrete IDT to an analog IDT
    analog_frame = circ_prep.discrete_to_analog(discrete_frame, gate_lengths)
    frame_name = f"{new_program_path}_analog_IDT_Frame.csv"
    analog_frame.to_csv(frame_name, index=False)
    total_shots = int(repeats * shots)
    dd_manager = DDManager(gate_lengths, program_qubits)
    # Find all possible DD combinations
    # all combinations is a list of all possible combinations of qubits
    qb = [int(i) for i in analog_frame.columns]
    all_combinations, sequence_strings, _ = dd_manager.generate_combinations(qb)
    # Removing the first combination (DD on none) since it has already been added
    # all_combinations = all_combinations[1:]
    baseline_circ = dd_manager.dataframe_to_circ(analog_frame,
                                                 qubits_to_consider=qubit_set,mode='normal')
    baseline_counts = circ_prep.execute_on_ideal_machine([baseline_circ],
                                                         total_shots, mode='normal')
    # Generating all DD sequences for circuit
    print('Generating all DD sequences for baseline circuit')
    all_circuits = dd_for_baseline_circ(all_combinations, dd_manager,
                                        analog_frame, circ_prep)
    circ_prep.save_circuit_svg(all_circuits[0], 'baseline')
    circ_prep.save_circuit_svg(all_circuits[-1], 'baseline_all')
    print('Generating all DD sequences for skeleton circuit')
    all_skeleton_circuits = dd_for_skeleton_circ(all_combinations, dd_manager,
                                                 analog_frame, circ_prep)
    circ_prep.save_circuit_svg(all_skeleton_circuits[0][0], 'skeleton')

    # Circuit conversion qasm for particular DD combination
    circ_prep.circ_to_qasm(all_circuits, sequence_strings, "baseline")
    circ_prep.circ_to_delay_qasm(all_circuits, sequence_strings, "baseline")
    circ_prep.circ_to_qasm(all_skeleton_circuits, sequence_strings, "skeleton")
    circ_prep.circ_to_delay_qasm(all_skeleton_circuits, sequence_strings, "skeleton")

    print('Real Machine Simulation Step for baseline circ')
    sim_baseline_circ(circ_prep, total_shots, all_circuits, baseline_counts)
    print('Real Machine Simulation Step for skeleton circ')
    sim_skeleton_circ(circ_prep, total_shots, all_skeleton_circuits, baseline_counts)
    print(f'DD successfully saved to {new_program_path}')

def sim_baseline_circ(circ_prep, total_shots, all_circuits, baseline_counts):
    """

    :param circ_prep:
    :param total_shots:
    :param all_circuits:
    :param baseline_counts:
    :return:
    """
    all_el_fidelity = []
    counts_vector = circ_prep.execute_on_ideal_machine(
        all_circuits, shots=total_shots, mode='normal')

    counts_vector_txt = pd.DataFrame(counts_vector)
    counts_vector_txt.to_csv(f"{circ_prep.result_path}_counts_vector.txt", index=False)

    for el_count in counts_vector:
        fide = 1 - circ_prep.total_variation_distance(baseline_counts[0].data, el_count.data)
        all_el_fidelity.append(fide)
    all_el_fidelity_txt = pd.DataFrame(all_el_fidelity)
    all_el_fidelity_txt.to_csv(f'{circ_prep.result_path}_all_el_fidelity.txt', index=False)


def sim_skeleton_circ(circ_prep, total_shots, all_skeleton_circuits, baseline_counts):
    """

    :param circ_prep:
    :param total_shots:
    :param all_skeleton_circuits:
    :param baseline_counts:
    :return:
    """
    all_skeleton_el_fidelity = []
    counts_vector_skeleton = circ_prep.execute_on_ideal_machine(
        all_skeleton_circuits, shots=total_shots, mode='dd')

    counts_vector_skeleton_txt = pd.DataFrame(counts_vector_skeleton)
    (counts_vector_skeleton_txt.to_csv
     (f'{circ_prep.result_path}_counts_vector_skeleton.txt', index=False))

    for el_count in counts_vector_skeleton:
        fide = 1 - circ_prep.total_variation_distance(baseline_counts[0].data, el_count.data)
        all_skeleton_el_fidelity.append(fide)
    all_skeleton_el_fidelity_txt = pd.DataFrame(all_skeleton_el_fidelity)
    (all_skeleton_el_fidelity_txt.to_csv
     (f'{circ_prep.result_path}_all_skeleton_el_fidelity.txt', index=False))

def dd_for_baseline_circ(all_combinations, dd_manager, analog_table, circ_prep):
    """
    :param all_combinations:
    :param dd_manager:
    :param analog_table:
    :param circ_prep:
    :return:
    """
    all_circuits = []
    all_gate_counts = []
    for el in all_combinations:
        # Creating the circuit for particular DD combination -- XYXY
        # analog_table = circ_prep.discrete_to_analog(discrete_frame, gate_lengths)
        baseline_circ = dd_manager.dataframe_to_circ(analog_table,
                                              qubits_to_consider=list(el), mode='xx')
        all_circuits.append(baseline_circ)
        op_dicts = circ_prep.gather_all_gate_counts(baseline_circ)
        all_gate_counts.append(op_dicts)

    return all_circuits

def dd_for_skeleton_circ(all_combinations, dd_manager, analog_table, circ_prep):
    """
    :param all_combinations:
    :param dd_manager:
    :param analog_table:
    :param circ_prep:
    :return:
    """
    all_circuits = []
    all_skeleton_gate_counts = []
    for el in all_combinations:
        # Creating the circuit for particular DD combination -- XYXY
        # analog_table = circ_prep.discrete_to_analog(discrete_frame, gate_lengths)
        circ = dd_manager.dataframe_to_skeleton_circ(analog_table,
                                                         qubits_to_consider=list(el), mode='xx')
        all_circuits.append(circ)
        op_dicts = circ_prep.gather_all_gate_counts(circ[0])
        all_skeleton_gate_counts.append(op_dicts)

    return all_circuits

if __name__ == '__main__':
    PREFIX_PATH = "benchmarks/"
    filelist = glob.glob(os.path.join(PREFIX_PATH, '*.qasm'))
    NEW_PATH = 'result/'

    for program_ in filelist:
        path, program_name = os.path.split(program_)
        each_program_path = os.path.join(NEW_PATH, program_name)
        run_all_experiments(program_, each_program_path)
        # save data_dictionary
        program_name_without_ext = os.path.splitext(program_name)[0]
        pkl_file_name = f"{program_name_without_ext}_dictionary.pkl"
        pkl_file_path = os.path.join(NEW_PATH, pkl_file_name)
