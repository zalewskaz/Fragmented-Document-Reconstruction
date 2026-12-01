import customtkinter as ctk
import cv2
import numpy as np
from models import ReconstructingMethod, ProjectSession, RotationOption, EdgePixelAttributionOption, ExtractionMethod
from .CTkSpinbox import CTkSpinbox

class SidebarFrameModule2(ctk.CTkFrame):
    def __init__(self, master, cmd_run_extract, cmd_straighten, cmd_run_reconstruct, cmd_save, **kwargs):
        super().__init__(master, width=220, corner_radius=0, **kwargs)
        self.grid_columnconfigure(0, weight=1)
        
        self.grid_rowconfigure(2, weight=1)

        # Extract
        self.extract_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.extract_frame.grid(row=0, column=0, sticky="nsew", pady=(0, 10))
        self.extract_frame.grid_columnconfigure(0, weight=1)
        
        # Reconstruct
        self.reconstruct_frame = ctk.CTkFrame(self, fg_color="transparent")
        self.reconstruct_frame.grid(row=1, column=0, sticky="nsew")
        self.reconstruct_frame.grid_columnconfigure(0, weight=1)

        self.init_extract(frame=self.extract_frame, cmd_run=cmd_run_extract, cmd_straighten=cmd_straighten)
        self.init_reconstruct(frame=self.reconstruct_frame, cmd_run=cmd_run_reconstruct, cmd_save=cmd_save)
        self.set_reconstruct_enabled(False)
        self.save_enabled = False  # the Save button starts greyed out

    def init_extract(self, frame, cmd_run, cmd_straighten):
        """Initialises the part of the sidebar responsible for extracting fragments."""
        # title
        self.title = ctk.CTkLabel(
            frame,
            text="Extracting",
            text_color="white",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.title.grid(row=0, column=0, padx=10, pady=10)

        # extraction method selection
        self.extract_opt_container = ctk.CTkFrame(frame, fg_color="transparent")
        self.extract_opt_container.grid(row=1, column=0, padx=20, pady=10, sticky="ew")
        self.extract_opt_container.grid_columnconfigure(1, weight=1)

        self.extract_opt_label = ctk.CTkLabel(
            self.extract_opt_container,
            text="Extraction method:"
        )
        self.extract_opt_label.grid(row=0, column=0, padx=(0, 10))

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
        self.run_extract_button.grid(row=2, column=0, padx=20, pady=10)

        # straighten fragments button - shows the extracted fragments rotated so their sides are axis-aligned
        self.straighten_button = ctk.CTkButton(
            frame,
            text="Straighten fragments",
            command=cmd_straighten
        )
        self.straighten_button.grid(row=3, column=0, padx=20, pady=10)

        # TODO: optionally add a manual override

    def init_reconstruct(self, frame, cmd_run, cmd_save):
        """Initialises the part of the sidebar responsible for image reconstruction."""
        # title
        self.title = ctk.CTkLabel(
            frame,
            text="Reconstructing",
            text_color="white",
            font=ctk.CTkFont(size=18, weight="bold"),
        )
        self.title.grid(row=0, column=0, columnspan=2, padx=10, pady=10)

        # Parameters menu
        self.param_frame = ctk.CTkFrame(frame)
        self.param_frame.grid(row=1, column=0, columnspan=2, padx=20, pady=6, sticky="ew")
        self.param_frame.grid_columnconfigure((0, 1), weight=1)

        self.param_label = ctk.CTkLabel(
            self.param_frame,
            text="Select parameters",
            text_color="white",
            font=ctk.CTkFont(size=14, weight="bold"),
        )
        self.param_label.grid(row=0, column=0, columnspan=2, padx=10, pady=(8, 4))

        # Reconstructing mode selection
        # TODO: optionally change into two dropdowns
        self.reconstruct_opt_container = ctk.CTkFrame(self.param_frame, fg_color="transparent")
        self.reconstruct_opt_container.grid(row=1, column=0, columnspan=2, padx=15, pady=5, sticky="ew")
        self.reconstruct_opt_container.grid_columnconfigure(1, weight=1)

        self.reconstruct_opt_label = ctk.CTkLabel(
            self.reconstruct_opt_container,
            text="Reconstructing method:"
        )
        self.reconstruct_opt_label.grid(row=0, column=0, padx=(0, 10))

        reconstruct_methods = [method.value for method in ReconstructingMethod]

        self.reconstruct_opt_dropdown = ctk.CTkOptionMenu(
            self.reconstruct_opt_container,
            values=reconstruct_methods,
            command=self.reconstruct_parameters_show
        )
        self.reconstruct_opt_dropdown.grid(row=0, column=1, sticky="ew")
        self.reconstruct_opt_dropdown.set(ReconstructingMethod.EMD.value)

        # Parameters for the selected splitting method
        self.dynamic_params_frame = ctk.CTkFrame(self.param_frame, fg_color="transparent")
        self.dynamic_params_frame.grid(row=2, column=0, columnspan=2, padx=10, pady=5, sticky="ew")
        self.dynamic_params_frame.grid_columnconfigure(1, weight=1)

        self.reconstruct_parameters_show(ReconstructingMethod.EMD.value)

        # Reset button
        self.reset_params_button = ctk.CTkButton(
            self.param_frame,
            text="Reset",
            command=self.reset_params_action
        )
        self.reset_params_button.grid(row=3, column=0, columnspan=2, padx=20, pady=(5, 10))

        # Run button
        self.run_button = ctk.CTkButton(
            frame,
            text="Run",
            command=cmd_run
        )
        self.run_button.grid(row=2, column=0, columnspan=2, padx=20, pady=6)

        # Save button - only in single mode, greyed out until there's a result to save
        self.save_button = ctk.CTkButton(
            frame,
            text="Save",
            command=cmd_save,
            state="disabled",
        )
        self.save_button.grid(row=3, column=0, columnspan=2, padx=20, pady=6)

    def reconstruct_parameters_show(self, reconstructing_mode_str):
        pass

    def get_extraction_method(self) -> str:
        """Retrieves the currently selected ExtractionMethod value."""
        return self.extract_opt_dropdown.get()

    def get_splitting_method(self):
        """Retrieves the currently selected reconstructing method."""
        return self.reconstruct_opt_dropdown.get()

    def reset_params_action(self):
        """Resets parameters to their default state."""
        reconstructing_method = self.get_reconstructing_method()
        self.reconstruct_parameters_show(reconstructing_method)

    def set_busy(self, busy: bool):
        """
        Locks or unlocks the buttons while a computation is running, so it can't be started twice.
        When unlocking, the reconstruction options and Save go back to the state they had before.
        """
        self.run_extract_button.configure(state="disabled" if busy else "normal")
        self.extract_opt_dropdown.configure(state="disabled" if busy else "normal")

        if busy:
            self.straighten_button.configure(state="disabled")
            self.reconstruct_opt_dropdown.configure(state="disabled")
            self.reset_params_button.configure(state="disabled")
            self.run_button.configure(state="disabled")
            self.save_button.configure(state="disabled")
        else:
            self.set_reconstruct_enabled(self.reconstruct_enabled)
            self.set_save_enabled(self.save_enabled)

    def set_save_enabled(self, enabled: bool):
        """Enables or disables the Save button."""
        self.save_enabled = enabled  # remembered, so set_busy can restore it after a computation
        self.save_button.configure(state="normal" if enabled else "disabled")

    def set_reconstruct_enabled(self, enabled: bool):
        """Enables or disables the options that need extracted fragments: straightening and reconstruction."""
        self.reconstruct_enabled = enabled  # remembered, so set_busy can restore it after a computation
        self.straighten_button.configure(state="normal" if enabled else "disabled")
        self.reconstruct_opt_dropdown.configure(state="normal" if enabled else "disabled")
        # TODO: disable everything in the dynamic params frame
        self.reset_params_button.configure(state="normal" if enabled else "disabled")
        self.run_button.configure(state="normal" if enabled else "disabled")
        # TODO: disable save if needed
        # self.save_button.configure(state="normal" if enabled else "disabled")

    def set_batch_mode(self, is_batch: bool):
        """Configures the UI layout for batch mode (one "Run & Save" button) or single mode (separate "Run" and "Save" buttons)."""
        if is_batch:
            self.run_button.configure(text="Run & Save")
            self.save_button.grid_remove()
        else:
            self.run_button.configure(text="Run")
            self.save_button.grid()
        self.set_save_enabled(False)

    def get_reconstruction_method(self):
        """Retrieves the currently selected reconstruction method."""
        return self.reconstruct_opt_dropdown.get()