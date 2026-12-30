import customtkinter as ctk
from models import ReconstructingMethod, ExtractionMethod
from reconstruction_algorithms.greedy_placer import SCORES
from reconstruction_algorithms.rectangle_reconstruction import PLACEMENTS
from .CTkSpinbox import CTkSpinbox


class SidebarFrameModule2(ctk.CTkFrame):
    def __init__(self, master, cmd_run_extract, cmd_straighten, cmd_run_reconstruct, cmd_save, cmd_stop, **kwargs):
        super().__init__(master, width=340, corner_radius=0, **kwargs)
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(0, weight=1)

        # Scrollable container so parameters never get clipped on smaller screens
        self.scroll_container = ctk.CTkScrollableFrame(self, fg_color="transparent", width=330)
        self.scroll_container.grid(row=0, column=0, sticky="nsew")
        self.scroll_container.grid_columnconfigure(0, weight=1)

        # Extract section
        self.extract_frame = ctk.CTkFrame(self.scroll_container, fg_color="transparent")
        self.extract_frame.grid(row=0, column=0, sticky="ew", pady=(4, 18))
        self.extract_frame.grid_columnconfigure(0, weight=1)

        # Reconstruct section
        self.reconstruct_frame = ctk.CTkFrame(self.scroll_container, fg_color="transparent")
        self.reconstruct_frame.grid(row=1, column=0, sticky="ew", pady=(4, 8))
        self.reconstruct_frame.grid_columnconfigure(0, weight=1)

        self.init_extract(frame=self.extract_frame, cmd_run=cmd_run_extract, cmd_straighten=cmd_straighten)
        self.init_reconstruct(frame=self.reconstruct_frame, cmd_run=cmd_run_reconstruct, cmd_save=cmd_save, cmd_stop=cmd_stop)
        self.batch_mode = False  # a folder is loaded: Run & Save extracts and reconstructs every image itself
        self.set_reconstruct_enabled(False)
        self.save_enabled = False  # the Save button starts greyed out

    def init_extract(self, frame, cmd_run, cmd_straighten):
        """Initialises the part of the sidebar responsible for extracting fragments."""
        self.extract_title = ctk.CTkLabel(
            frame,
            text="Extracting",
            text_color="white",
            font=ctk.CTkFont(size=19, weight="bold"),
        )
        self.extract_title.grid(row=0, column=0, padx=10, pady=(6, 6))

        # Extraction method selection
        self.extract_opt_container = ctk.CTkFrame(frame, fg_color="transparent")
        self.extract_opt_container.grid(row=1, column=0, padx=14, pady=4, sticky="ew")
        self.extract_opt_container.grid_columnconfigure(1, weight=1)

        self.extract_opt_label = ctk.CTkLabel(
            self.extract_opt_container,
            text="Extraction method:"
        )
        self.extract_opt_label.grid(row=0, column=0, padx=(0, 8))

        self.extract_opt_dropdown = ctk.CTkOptionMenu(
            self.extract_opt_container,
            values=[method.value for method in ExtractionMethod]
        )
        self.extract_opt_dropdown.grid(row=0, column=1, sticky="ew")
        self.extract_opt_dropdown.set(ExtractionMethod.FLOOD_FILL.value)

        # show fragment borders button
        self.run_extract_button = ctk.CTkButton(
            frame,
            text="Show fragment borders",
            command=cmd_run
        )
        self.run_extract_button.grid(row=2, column=0, padx=20, pady=4)

        # straighten fragments button - shows the extracted fragments rotated so their sides are axis-aligned
        self.straighten_button = ctk.CTkButton(
            frame,
            text="Straighten fragments",
            command=cmd_straighten
        )
        self.straighten_button.grid(row=3, column=0, padx=20, pady=4)

    def init_reconstruct(self, frame, cmd_run, cmd_save, cmd_stop):
        """Initialises the part of the sidebar responsible for image reconstruction."""
        self.reconstruct_title = ctk.CTkLabel(
            frame,
            text="Reconstructing",
            text_color="white",
            font=ctk.CTkFont(size=19, weight="bold"),
        )
        self.reconstruct_title.grid(row=0, column=0, columnspan=2, padx=10, pady=(6, 6))

        # Main outer parameter frame (explicit card color matching Module 1)
        self.param_frame = ctk.CTkFrame(
            frame,
            fg_color=("gray85", "gray20"),
            corner_radius=8,
        )
        self.param_frame.grid(row=1, column=0, columnspan=2, padx=14, pady=4, sticky="ew")
        self.param_frame.grid_columnconfigure((0, 1), weight=1)

        self.param_label = ctk.CTkLabel(
            self.param_frame,
            text="Select parameters",
            text_color="white",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.param_label.grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 4))

        # Reconstructing mode selection
        self.reconstruct_opt_container = ctk.CTkFrame(self.param_frame, fg_color="transparent")
        self.reconstruct_opt_container.grid(row=1, column=0, columnspan=2, padx=12, pady=4, sticky="ew")
        self.reconstruct_opt_container.grid_columnconfigure(1, weight=1)

        self.reconstruct_opt_label = ctk.CTkLabel(
            self.reconstruct_opt_container,
            text="Reconstructing method:"
        )
        self.reconstruct_opt_label.grid(row=0, column=0, padx=(0, 8))

        reconstruct_methods = [method.value for method in ReconstructingMethod]

        self.reconstruct_opt_dropdown = ctk.CTkOptionMenu(
            self.reconstruct_opt_container,
            values=reconstruct_methods,
            command=self.reconstruct_parameters_show
        )
        self.reconstruct_opt_dropdown.grid(row=0, column=1, sticky="ew")
        self.reconstruct_opt_dropdown.set(ReconstructingMethod.AUTO.value)

        # Parameters for the selected reconstruction method
        self.dynamic_params_frame = ctk.CTkFrame(self.param_frame, fg_color="transparent")
        self.dynamic_params_frame.grid(row=2, column=0, columnspan=2, padx=10, pady=2, sticky="ew")
        self.dynamic_params_frame.grid_columnconfigure(1, weight=1)

        # Reset button
        self.reset_params_button = ctk.CTkButton(
            self.param_frame,
            text="Reset",
            command=self.reset_params_action
        )
        self.reset_params_button.grid(row=3, column=0, columnspan=2, padx=14, pady=(6, 10))

        self.reconstruct_parameters_show(ReconstructingMethod.AUTO.value)

        # Run and Save buttons placed side by side
        self.reconstruct_buttons_frame = ctk.CTkFrame(frame, fg_color="transparent")
        self.reconstruct_buttons_frame.grid(row=2, column=0, columnspan=2, padx=14, pady=(6, 8), sticky="ew")
        self.reconstruct_buttons_frame.grid_columnconfigure((0, 1), weight=1)

        self.run_button = ctk.CTkButton(
            self.reconstruct_buttons_frame,
            text="Run",
            command=cmd_run
        )
        self.run_button.grid(row=0, column=0, padx=(0, 4), sticky="ew")

        self.save_button = ctk.CTkButton(
            self.reconstruct_buttons_frame,
            text="Save",
            command=cmd_save,
            state="disabled",
        )
        self.save_button.grid(row=0, column=1, padx=(4, 0), sticky="ew")

        # Stop button - active only while a computation is running
        self.stop_button = ctk.CTkButton(
            self.reconstruct_buttons_frame,
            text="Stop",
            command=cmd_stop,
            state="disabled",
        )
        self.stop_button.grid(row=1, column=0, columnspan=2, pady=(6, 0), sticky="ew")

    def reconstruct_parameters_show(self, reconstruction_mode_str):
        reconstruction_mode = ReconstructingMethod(reconstruction_mode_str)

        if reconstruction_mode == ReconstructingMethod.AUTO:
            self.reset_params_button.grid_remove()
        else:
            self.reset_params_button.grid()

        for widget in self.dynamic_params_frame.winfo_children():
            widget.destroy()

        def add_boxed_section(parent, grid_row, title, specs, pad_last=True):
            box = ctk.CTkFrame(
                parent,
                fg_color="transparent",
                border_width=1,
                border_color=("gray65", "gray35"),
                corner_radius=8,
            )
            box.grid(row=grid_row, column=0, columnspan=2, pady=5, sticky="ew")
            box.grid_columnconfigure(1, weight=1)

            ctk.CTkLabel(
                box,
                text=title,
                font=ctk.CTkFont(weight="bold"),
            ).grid(row=0, column=0, columnspan=2, padx=8, pady=(5, 3), sticky="w")

            for idx, (label_text, attr_name, start_val, min_val, max_val, step) in enumerate(specs, start=1):
                # Larger bottom padding on the last item so it doesn't touch the frame border
                bottom_pad = 10 if (pad_last and idx == len(specs)) else 2

                ctk.CTkLabel(
                    box,
                    text=label_text,
                ).grid(row=idx, column=0, padx=(8, 8), pady=(2, bottom_pad), sticky="w")

                spinbox = CTkSpinbox(
                    box,
                    start_value=start_val,
                    min_value=min_val,
                    max_value=max_val,
                    step=step,
                )
                spinbox.grid(row=idx, column=1, padx=(0, 8), pady=(2, bottom_pad), sticky="ew")
                setattr(self, attr_name, spinbox)

            return box

        self.dynamic_params_frame.grid_columnconfigure(1, weight=1)

        match reconstruction_mode:
            case ReconstructingMethod.AUTO:
                ctk.CTkLabel(
                    self.dynamic_params_frame,
                    text="Parameters are selected automatically based on fragment shapes.",
                    text_color="gray70",
                    wraplength=260,
                    justify="left",
                ).grid(row=0, column=0, columnspan=2, padx=4, pady=(4, 8), sticky="w")

            case ReconstructingMethod.EVOLUTION:
                def set_spinbox_state(spinbox, state):
                    for child in spinbox.winfo_children():
                        try:
                            child.configure(state=state)
                        except (ValueError, TypeError):
                            pass

                def on_funkhouser_toggle():
                    state = "normal" if self.funkhouser_var.get() else "disabled"
                    set_spinbox_state(self.top_k_entry, state)

                row = 0

                # --- Funkhouser pairwise pre-matching ---
                self.funkhouser_var = ctk.BooleanVar(value=False)
                self.funkhouser_checkbox = ctk.CTkCheckBox(
                    self.dynamic_params_frame,
                    text="Use Funkhouser pairwise matching",
                    variable=self.funkhouser_var,
                    command=on_funkhouser_toggle,
                )
                self.funkhouser_checkbox.grid(row=row, column=0, columnspan=2, pady=(2, 2), sticky="w")
                row += 1

                ctk.CTkLabel(
                    self.dynamic_params_frame,
                    text="Top-K matches (Funkhouser):"
                ).grid(row=row, column=0, padx=(0, 8), pady=(2, 4), sticky="w")

                self.top_k_entry = CTkSpinbox(
                    self.dynamic_params_frame,
                    start_value=5,
                    min_value=1,
                    max_value=20,
                    step=1,
                )
                set_spinbox_state(self.top_k_entry, "disabled")
                self.top_k_entry.grid(row=row, column=1, pady=(2, 4), sticky="ew")
                row += 1

                # --- Frame 1: Performance-affecting parameters ---
                perf_specs = [
                    ("Generations:", "generations_entry", 300, 50, 1000, 10),
                    ("Population size:", "pop_size_entry", 150, 20, 500, 10),
                    ("Scale factor:", "scale_factor_entry", 4.0, 1.0, 8.0, 0.5),
                    ("Anchor step (px):", "step_px_entry", 16, 4, 64, 2),
                    ("Min edge length (px):", "min_edge_len_entry", 50.0, 10.0, 150.0, 5.0),
                ]
                add_boxed_section(
                    self.dynamic_params_frame,
                    row,
                    "Parameters affecting execution time:",
                    perf_specs,
                )
                row += 1

                # --- Frame 2: Fitness function weights ---
                weight_specs = [
                    ("Overlap penalty:", "w_overlap_entry", 1200.0, 0.0, 10000.0, 100.0),
                    ("Out of bounds penalty:", "w_out_entry", 2500.0, 0.0, 10000.0, 100.0),
                    ("Compactness penalty:", "w_compact_entry", 2.5, 0.0, 20.0, 0.5),
                    ("Edge length reward:", "w_edge_len_entry", 60.0, 0.0, 500.0, 5.0),
                    ("Color diff penalty:", "w_color_diff_entry", 1.5, 0.0, 20.0, 0.5),
                    ("Closed cycles reward:", "w_cycle_entry", 6000.0, 0.0, 20000.0, 250.0),
                    ("Ink continuity reward:", "w_ink_match_entry", 300.0, 0.0, 2000.0, 25.0),
                ]
                add_boxed_section(
                    self.dynamic_params_frame,
                    row,
                    "Fitness function weights:",
                    weight_specs,
                )
                row += 1

                # --- Frame 3: Other parameters (at the end) ---
                other_specs = [
                    ("Crossover probability:", "crossover_prob_entry", 0.8, 0.0, 1.0, 0.05),
                    ("Mutation probability:", "mutation_prob_entry", 0.25, 0.0, 1.0, 0.05),
                    ("Tournament size (k):", "tournament_k_entry", 3, 2, 10, 1),
                    ("Max Jaccard similarity:", "max_jaccard_entry", 0.85, 0.1, 1.0, 0.05),
                    ("Contour approx epsilon:", "epsilon_entry", 0.012, 0.002, 0.05, 0.002),
                ]
                add_boxed_section(
                    self.dynamic_params_frame,
                    row,
                    "Other parameters:",
                    other_specs,
                )

            case ReconstructingMethod.EMD:
                row = 0

                # --- Frame 1: Performance-affecting parameters ---
                emd_perf_specs = [
                    ("Seeds per pair:", "emd_seeds_entry", 24, 4, 64, 4),
                    ("EMD tolerance (eps ratio):", "emd_eps_ratio_entry", 0.028, 0.004, 0.08, 0.004),
                ]
                perf_box = add_boxed_section(
                    self.dynamic_params_frame,
                    row,
                    "Parameters affecting execution time:",
                    emd_perf_specs,
                    pad_last=False,
                )
                cut_mode_row = len(emd_perf_specs) + 1
                ctk.CTkLabel(
                    perf_box,
                    text="Cut mode:",
                ).grid(row=cut_mode_row, column=0, padx=(8, 8), pady=(2, 10), sticky="w")

                self.emd_cut_mode_dropdown = ctk.CTkOptionMenu(
                    perf_box,
                    values=["Auto", "Curved", "Straight"],
                )
                self.emd_cut_mode_dropdown.grid(row=cut_mode_row, column=1, padx=(0, 8), pady=(2, 10), sticky="ew")
                self.emd_cut_mode_dropdown.set("Auto")
                row += 1

                # --- Frame 2: Other parameters ---
                emd_other_specs = [
                    ("Min seam length (px):", "emd_min_len_entry", 25.0, 5.0, 150.0, 5.0),
                ]
                other_box = add_boxed_section(
                    self.dynamic_params_frame,
                    row,
                    "Other parameters:",
                    emd_other_specs,
                    pad_last=False,
                )

                self.emd_allow_blank_var = ctk.BooleanVar(value=False)
                self.emd_allow_blank_checkbox = ctk.CTkCheckBox(
                    other_box,
                    text="Allow blank borders",
                    variable=self.emd_allow_blank_var,
                )
                self.emd_allow_blank_checkbox.grid(row=2, column=0, columnspan=2, padx=8, pady=(4, 4), sticky="w")

                self.emd_force_attach_var = ctk.BooleanVar(value=True)
                self.emd_force_attach_checkbox = ctk.CTkCheckBox(
                    other_box,
                    text="Force attach remaining scraps",
                    variable=self.emd_force_attach_var,
                )
                self.emd_force_attach_checkbox.grid(row=3, column=0, columnspan=2, padx=8, pady=(2, 10), sticky="w")
            
            case ReconstructingMethod.PAIRWISE:
                row = 0

                # --- Frame 1: Matching algorithm options ---
                algo_box = add_boxed_section(
                    self.dynamic_params_frame,
                    row,
                    "Matching algorithm options:",
                    [],
                    pad_last=False,
                )

                # Row 2: Conditional controls (shown/hidden based on algorithm)
                self.use_anchor_var = ctk.BooleanVar(value=False)
                self.use_anchor_checkbox = ctk.CTkCheckBox(
                    algo_box,
                    text="use anchor",
                    variable=self.use_anchor_var,
                )
                self.use_anchor_checkbox.grid(row=2, column=0, columnspan=2, padx=8, pady=(2, 6), sticky="w")

                self._anchor_side_label = ctk.CTkLabel(
                    algo_box,
                    text="Anchor:",
                )
                self._anchor_side_label.grid(row=2, column=0, padx=(8, 8), pady=(2, 6), sticky="w")

                # Row 3: Blank-edge protection checkbox
                self.blank_edge_protection_var = ctk.BooleanVar(value=True)
                self.blank_edge_protection_checkbox = ctk.CTkCheckBox(
                    algo_box,
                    text="blank edge protection",
                    variable=self.blank_edge_protection_var,
                )
                self.blank_edge_protection_checkbox.grid(
                    row=3, column=0, columnspan=2, padx=8, pady=(2, 10), sticky="w"
                )

                # Row 4: Ratio normalization checkbox
                self.ratio_normalization_var = ctk.BooleanVar(value=False)
                self.ratio_normalization_checkbox = ctk.CTkCheckBox(
                    algo_box,
                    text="ratio normalization",
                    variable=self.ratio_normalization_var,
                )
                self.ratio_normalization_checkbox.grid(
                    row=4, column=0, columnspan=2, padx=8, pady=(2, 10), sticky="w"
                )

                # Row 5: Best buddies checkbox
                self.use_best_buddies_var = ctk.BooleanVar(value=False)
                self.use_best_buddies_checkbox = ctk.CTkCheckBox(
                    algo_box,
                    text="best buddies",
                    variable=self.use_best_buddies_var,
                )
                self.use_best_buddies_checkbox.grid(
                    row=5, column=0, columnspan=2, padx=8, pady=(2, 10), sticky="w"
                )

                def _update_algo_controls(_=None):
                    algo = self.matching_algo_dropdown.get()
                    anchor_side = self.anchor_side_dropdown.get()

                    self.use_anchor_checkbox.grid_remove()
                    self._anchor_side_label.grid_remove()
                    self.anchor_side_dropdown.grid_remove()
                    self.blank_edge_protection_checkbox.grid_remove()
                    self.ratio_normalization_checkbox.grid_remove()
                    self.use_best_buddies_checkbox.grid_remove()

                    if algo == "atsp":
                        self.use_anchor_checkbox.grid()
                        self.blank_edge_protection_checkbox.grid()
                        self.ratio_normalization_checkbox.grid()
                        self.use_best_buddies_checkbox.grid()
                    elif algo == "greedy recursive":
                        self.blank_edge_protection_checkbox.grid()
                        self.ratio_normalization_checkbox.grid()
                        self.use_best_buddies_checkbox.grid()
                    elif algo == "append to anchor":
                        self._anchor_side_label.grid()
                        self.anchor_side_dropdown.grid()
                        if anchor_side == "both":
                            self.blank_edge_protection_checkbox.grid()

                self.anchor_side_dropdown = ctk.CTkOptionMenu(
                    algo_box,
                    values=["single_side", "both"],
                    command=_update_algo_controls,
                )
                self.anchor_side_dropdown.grid(row=2, column=1, padx=(0, 8), pady=(2, 6), sticky="ew")
                self.anchor_side_dropdown.set("both")

                ctk.CTkLabel(
                    algo_box,
                    text="Matching algorithm:",
                ).grid(row=1, column=0, padx=(8, 8), pady=(2, 6), sticky="w")

                self.matching_algo_dropdown = ctk.CTkOptionMenu(
                    algo_box,
                    values=["atsp", "greedy recursive", "append to anchor"],
                    command=_update_algo_controls,
                )
                self.matching_algo_dropdown.grid(row=1, column=1, padx=(0, 8), pady=(2, 6), sticky="ew")
                self.matching_algo_dropdown.set("greedy recursive")
                _update_algo_controls()
                row += 1

                # --- Frame 2: Match scoring options ---
                scoring_specs = [
                    ("Blur fraction:", "blur_fraction_entry", 0.5, 0.0, 1.0, 0.1),
                ]
                scoring_box = add_boxed_section(
                    self.dynamic_params_frame,
                    row,
                    "Match scoring options:",
                    scoring_specs,
                    pad_last=True,
                )

                self._blur_fraction_widgets = scoring_box.grid_slaves(row=1)
                for widget in self._blur_fraction_widgets:
                    widget.grid(row=3)

                ctk.CTkLabel(
                    scoring_box,
                    text="Scoring function:",
                ).grid(row=1, column=0, padx=(8, 8), pady=(2, 6), sticky="w")

                self._scoring_norm_label = ctk.CTkLabel(
                    scoring_box,
                    text="Norm:",
                )
                self._scoring_norm_label.grid(row=2, column=0, padx=(8, 8), pady=(2, 6), sticky="w")

                self.scoring_norm_dropdown = ctk.CTkOptionMenu(
                    scoring_box,
                    values=["L1", "L2"],
                )
                self.scoring_norm_dropdown.grid(row=2, column=1, padx=(0, 8), pady=(2, 6), sticky="ew")
                self.scoring_norm_dropdown.set("L1")

                self._norm_widgets = [self._scoring_norm_label, self.scoring_norm_dropdown]

                def _on_scoring_function_change(choice: str):
                    uses_blur_and_norm = choice in (
                        "compare edge pixels",
                        "linear gradient extrapolation",
                    )
                    for widget in self._blur_fraction_widgets + self._norm_widgets:
                        if uses_blur_and_norm:
                            widget.grid()
                        else:
                            widget.grid_remove()

                self.scoring_function_dropdown = ctk.CTkOptionMenu(
                    scoring_box,
                    values=[
                        "compare edge pixels",
                        "linear gradient extrapolation",
                        "mahalanobis gradient compatibility",
                    ],
                    command=_on_scoring_function_change,
                )
                self.scoring_function_dropdown.grid(row=1, column=1, padx=(0, 8), pady=(2, 6), sticky="ew")
                self.scoring_function_dropdown.set("mahalanobis gradient compatibility")
                _on_scoring_function_change("mahalanobis gradient compatibility")


            case ReconstructingMethod.RECTANGLES:
                def add_dropdown(row, label_text, values):
                    ctk.CTkLabel(
                        self.dynamic_params_frame,
                        text=label_text,
                    ).grid(row=row, column=0, padx=(0, 8), pady=4, sticky="w")
                    dropdown = ctk.CTkOptionMenu(self.dynamic_params_frame, values=values)
                    dropdown.grid(row=row, column=1, pady=4, sticky="ew")
                    dropdown.set(values[0])
                    return dropdown

                self.placement_dropdown = add_dropdown(0, "Placement:", PLACEMENTS)
                self.score_dropdown = add_dropdown(1, "Layout score:", SCORES)

                self.text_direction_var = ctk.BooleanVar(value=False)
                self.text_direction_checkbox = ctk.CTkCheckBox(
                    self.dynamic_params_frame,
                    text="Use text direction (OCR)",
                    variable=self.text_direction_var,
                )
                self.text_direction_checkbox.grid(row=2, column=0, columnspan=2, pady=(4, 8), sticky="w")

    def get_extraction_method(self) -> str:
        """Retrieves the currently selected ExtractionMethod value."""
        return self.extract_opt_dropdown.get()

    def get_splitting_method(self):
        """Retrieves the currently selected reconstructing method."""
        return self.reconstruct_opt_dropdown.get()

    def reset_params_action(self):
        """Resets parameters to their default state."""
        reconstructing_method = self.get_reconstruction_method()
        self.reconstruct_parameters_show(reconstructing_method)

    def set_busy(self, busy: bool):
        """
        Locks or unlocks the buttons while a computation is running, so it can't be started twice.
        When unlocking, the reconstruction options and Save go back to the state they had before.
        """
        self.run_extract_button.configure(state="disabled" if busy else "normal")
        self.extract_opt_dropdown.configure(state="disabled" if busy else "normal")
        self.reconstruct_opt_dropdown.configure(state="disabled" if busy else "normal")
        self.reset_params_button.configure(state="disabled" if busy else "normal")
        self.stop_button.configure(state="normal" if busy else "disabled")

        if busy:
            self.straighten_button.configure(state="disabled")
            self.run_button.configure(state="disabled")
            self.save_button.configure(state="disabled")
        else:
            self.set_reconstruct_enabled(self.reconstruct_enabled)
            self.set_save_enabled(self.save_enabled)

    def set_save_enabled(self, enabled: bool):
        """Enables or disables the Save button."""
        self.save_enabled = enabled
        self.save_button.configure(state="normal" if enabled else "disabled")

    def set_reconstruct_enabled(self, enabled: bool):
        """
        Enables or disables the options that need extracted fragments: straightening and reconstruction.
        In batch mode Run & Save is always enabled - it extracts the fragments of every image itself.
        """
        self.reconstruct_enabled = enabled
        self.straighten_button.configure(state="normal" if enabled else "disabled")
        self.run_button.configure(state="normal" if enabled or self.batch_mode else "disabled")

    def set_batch_mode(self, is_batch: bool):
        """Configures the UI layout for batch mode (one "Run & Save" button) or single mode (separate "Run" and "Save" buttons)."""
        self.batch_mode = is_batch
        if is_batch:
            self.run_button.configure(text="Run & Save")
            self.save_button.grid_remove()
            self.run_button.grid_configure(columnspan=2, padx=0)
        else:
            self.run_button.configure(text="Run")
            self.run_button.grid_configure(columnspan=1, padx=(0, 4))
            self.save_button.grid()
        self.set_reconstruct_enabled(self.reconstruct_enabled)
        self.set_save_enabled(False)

    def get_reconstruction_method(self):
        """Retrieves the currently selected reconstruction method."""
        return self.reconstruct_opt_dropdown.get()

    def get_reconstruct_parameters(self) -> dict:
        """Retrieves the currently selected parameters for the active reconstruction method."""
        method = self.get_reconstruction_method()
        params = {}

        def get_val(spinbox, cast_fn, default):
            val = spinbox.get()
            return cast_fn(val) if val is not None else default

        match method:
            case ReconstructingMethod.EVOLUTION.value:
                params = {
                    "funkhouser": bool(self.funkhouser_var.get()),
                    "top_k": get_val(self.top_k_entry, int, 5),
                    "generations": get_val(self.generations_entry, int, 300),
                    "pop_size": get_val(self.pop_size_entry, int, 150),
                    "scale_factor": get_val(self.scale_factor_entry, float, 4.0),
                    "step_px": get_val(self.step_px_entry, int, 16),
                    "min_edge_len": get_val(self.min_edge_len_entry, float, 50.0),
                    "crossover_prob": get_val(self.crossover_prob_entry, float, 0.8),
                    "mutation_prob": get_val(self.mutation_prob_entry, float, 0.25),
                    "k": get_val(self.tournament_k_entry, int, 3),
                    "max_jaccard": get_val(self.max_jaccard_entry, float, 0.85),
                    "epsilon": get_val(self.epsilon_entry, float, 0.012),
                    "w_overlap": get_val(self.w_overlap_entry, float, 1200.0),
                    "w_out": get_val(self.w_out_entry, float, 2500.0),
                    "w_compact": get_val(self.w_compact_entry, float, 2.5),
                    "w_edge_len": get_val(self.w_edge_len_entry, float, 60.0),
                    "w_color_diff": get_val(self.w_color_diff_entry, float, 1.5),
                    "w_cycle": get_val(self.w_cycle_entry, float, 6000.0),
                    "w_ink_match": get_val(self.w_ink_match_entry, float, 300.0),
                }

            case ReconstructingMethod.EMD.value:
                params = {
                    "cut_mode": self.emd_cut_mode_dropdown.get().lower(),
                    "eps_ratio": get_val(self.emd_eps_ratio_entry, float, 0.028),
                    "min_common_len": get_val(self.emd_min_len_entry, float, 25.0),
                    "allow_blank_borders": bool(self.emd_allow_blank_var.get()),
                    "force_attach_orphans": bool(self.emd_force_attach_var.get()),
                    "seeds_per_pair": get_val(self.emd_seeds_entry, int, 24),
                }

            case ReconstructingMethod.PAIRWISE.value:
                matching_algo = self.matching_algo_dropdown.get()
                scoring_function = self.scoring_function_dropdown.get()

                params = {
                    "matching_algorithm": matching_algo,
                    "scoring_function": scoring_function,
                }

                if matching_algo == "atsp":
                    params["use_anchor"] = bool(self.use_anchor_var.get())
                    params["blank_edge_protection"] = bool(self.blank_edge_protection_var.get())
                    params["ratio_normalization"] = bool(self.ratio_normalization_var.get())
                    params["use_best_buddies"] = bool(self.use_best_buddies_var.get())
                elif matching_algo == "greedy recursive":
                    params["blank_edge_protection"] = bool(self.blank_edge_protection_var.get())
                    params["ratio_normalization"] = bool(self.ratio_normalization_var.get())
                    params["use_best_buddies"] = bool(self.use_best_buddies_var.get())
                elif matching_algo == "append to anchor":
                    anchor_side = self.anchor_side_dropdown.get()
                    params["anchor"] = anchor_side
                    if anchor_side == "both":
                        params["blank_edge_protection"] = bool(self.blank_edge_protection_var.get())

                if scoring_function in ("compare edge pixels", "linear gradient extrapolation"):
                    params["scoring_norm"] = self.scoring_norm_dropdown.get()
                    params["blur_fraction"] = get_val(self.blur_fraction_entry, float, 0.5)

            case ReconstructingMethod.RECTANGLES.value:
                params = {
                    "placement": self.placement_dropdown.get(),
                    "score": self.score_dropdown.get(),
                    "use_text_direction": bool(self.text_direction_var.get()),
                }

        return params