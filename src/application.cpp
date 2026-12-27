#include "application.hpp"
#include "version.hpp"
#include "performance_logger.hpp"
#include "performance_application_def.hpp"

#include <reference_manager.hpp>
#include <utilities/MathUtilities.h>
#include <utilities/LoggerUtilities.h>
#include <SFML/Graphics.hpp>
#include <imgui.h>

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
Application::Application(std::string name, sf::RenderWindow& window) :
    Object(name, NULL),
    m_zoomAmount(1.1F), // zoom by 10%
    m_apiDir(utilities::file::GetExecutablePath()),
    m_cfgFilePath(m_apiDir + std::string("\\") + std::string( APPLICATION_NAME ) + std::string("_cfg.xml")),
    m_perFilePath(m_apiDir + std::string("\\") + std::string( APPLICATION_NAME ) + std::string("_per.csv")),
    m_logFilePath(m_apiDir + std::string("\\") + std::string( APPLICATION_NAME ) + std::string("_log.txt")),
    m_guiFilePath(m_apiDir + std::string("\\") + std::string( APPLICATION_NAME ) + std::string("_gui.ini")),
    m_Window (window),
    m_Widgets(m_Window, *this, m_guiFilePath),
    m_World  ("World", this),
    m_EntityFactory("EntityFactory", this),
    m_ConstElementsFactory("ConstElementsFactory", this),
    m_FontFactory("FontFactory", this),
    m_EnergyPointsFactory("EnergyPointsFactory", this),
    m_Zones("Zones", &m_World),
    m_Probe("Probe", &m_World),
    m_Mechanisms("Mechanisms", &m_World),
    m_Flora("Flora", &m_World),
    m_Fauna("Fauna", &m_World),
    m_EnvironmentEditor(m_ConstElementsFactory, m_EnergyPointsFactory, m_Zones),
    lineCreateState(0)
{
    std::string applicationId  = "0.01";
    /*
                                 std::string( MERCURIAL_AUTHOR ) + std::string(" ") +
                                 std::string( MERCURIAL_DATE_TIME ) + std::string(" ") +
                                 utilities::math::IntToStr( MERCURIAL_REVISION );
    */

    // Logger Setup
    LOGGERINS().LogPath = m_logFilePath;

    LOGGER( LOG_INFO << APPLICATION_NAME << " Start Initializing" );

    PERFORMANCE_INITIALIZE(applicationId);

    m_Window.setTitle(std::string(APPLICATION_NAME) + std::string(" Rev: ") + applicationId);

    sf::View view(window.getDefaultView());

    window.setView(view);

    // Connect Signals
    m_EntityFactory.signalEntityAdd.connect(&m_World, &World::AddShell);
	m_EntityFactory.signalEntityDel.connect(&m_World, &World::DelShell);
    m_EntityFactory.signalContainerSelectionChanged.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::SetObject);
    m_EntityFactory.signalContainerSelectionChanged.connect(&m_Widgets.GetAnnViewerWidget(), &AnnViewerWidget::SetObject);
    m_EntityFactory.signalContainerSelectionChanged.connect(&m_Widgets.GetVisionViewerWidget(), &VisionViewerWidget::SetObject);
    m_EntityFactory.signalContainerSelectionChanged.connect(&m_Widgets.GetGenomeWidget(), &GenomeWidget::SetObject);
    m_EntityFactory.signalContainerSelectionChanged.connect(&m_Widgets.GetRankingWidget(), &RankingWidget::SetObject);
    m_ConstElementsFactory.signalElementAdd.connect(&m_World, &World::AddConst);
    m_ConstElementsFactory.signalElementDel.connect(&m_World, &World::DelConst);
    m_ConstElementsFactory.signalContainerSelectionChanged.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::SetObject);
    m_EnergyPointsFactory.signalElementAdd.connect(&m_World, &World::AddConst);
    m_EnergyPointsFactory.signalElementDel.connect(&m_World, &World::DelConst);
    m_EntityFactory.signalEntityDied.connect(&m_EnergyPointsFactory, &EnergyPointsFactory::SeedFromDeath);
    m_EnergyPointsFactory.signalContainerSelectionChanged.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::SetObject);
    m_Zones.signalElementAdd.connect(&m_World, &World::AddConst);
    m_Zones.signalElementDel.connect(&m_World, &World::DelConst);
    m_Zones.signalContainerSelectionChanged.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::SetObject);
    m_Zones.signalContainerObjectDisposed.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::OnObjectDisposed);
    m_Mechanisms.signalElementAdd.connect(&m_World, &World::AddConst);
    m_Mechanisms.signalElementDel.connect(&m_World, &World::DelConst);
    m_Mechanisms.signalContainerSelectionChanged.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::SetObject);
    m_Mechanisms.signalContainerObjectDisposed.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::OnObjectDisposed);
    m_Flora.signalElementAdd.connect(&m_World, &World::AddConst);
    m_Flora.signalElementDel.connect(&m_World, &World::DelConst);
    m_Flora.signalContainerSelectionChanged.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::SetObject);
    m_Flora.signalContainerObjectDisposed.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::OnObjectDisposed);
    m_Flora.SetSources(&m_World, &m_Zones, &m_EnergyPointsFactory);
    m_Fauna.signalElementAdd.connect(&m_World, &World::AddConst);
    m_Fauna.signalElementDel.connect(&m_World, &World::DelConst);
    m_Fauna.SetSources(&m_World, &m_Zones, &m_Flora);
    m_EnergyPointsFactory.SetZones(&m_Zones);
    m_EntityFactory.SetZones(&m_Zones);

    // Removed objects (dead creatures, eaten energy, deleted lines) leave the views showing them
    m_EntityFactory.signalContainerObjectDisposed.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::OnObjectDisposed);
    m_EntityFactory.signalContainerObjectDisposed.connect(&m_Widgets.GetAnnViewerWidget(), &AnnViewerWidget::OnObjectDisposed);
    m_EntityFactory.signalContainerObjectDisposed.connect(&m_Widgets.GetVisionViewerWidget(), &VisionViewerWidget::OnObjectDisposed);
    m_EntityFactory.signalContainerObjectDisposed.connect(&m_Widgets.GetGenomeWidget(), &GenomeWidget::OnObjectDisposed);
    m_EntityFactory.signalContainerObjectDisposed.connect(&m_Widgets.GetRankingWidget(), &RankingWidget::OnObjectDisposed);
    m_ConstElementsFactory.signalContainerObjectDisposed.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::OnObjectDisposed);
    m_EnergyPointsFactory.signalContainerObjectDisposed.connect(&m_Widgets.GetPropertyEditorWidget(), &PropertyEditorWidget::OnObjectDisposed);

    m_Widgets.GetInformationWidget().SetEntityFactory(m_EntityFactory);
    m_Widgets.GetGenomeWidget().SetEntityFactory(m_EntityFactory);
    m_Widgets.GetRankingWidget().SetEntityFactory(m_EntityFactory);
    m_Widgets.GetRankingWidget().SetZones(m_Zones);
    m_Widgets.GetInformationWidget().SetZones(m_Zones);

    // World settings (zones, probe) in the property editor, the object is not owned by the pointer
    m_Widgets.SetWorldObject(smart_ptr<codeframe::ObjectNode>(&m_World, [](codeframe::ObjectNode*) {}));

    LOGGER( LOG_INFO << APPLICATION_NAME << " Initialized" );

    LOGGERINS().OnMessage.connect(&m_Widgets.GetConsoleWidget(), &ConsoleWidget::OnLogMessage);

    LOGGER( LOG_INFO << APPLICATION_NAME << " Start Processing" );

    PERFORMANCE_ADD( PERFORMANCE_LOAD_XML_FILE,         "Load Xml File" );
    PERFORMANCE_ADD( PERFORMANCE_BOX2D_FULL_PHYSIC_SYM, "Box2d physic symulation" );
    PERFORMANCE_ADD( PERFORMANCE_RENDER_GRAPHIC,        "Render graphic" );
    PERFORMANCE_ADD( PERFORMANCE_CALCULATE_NEURONS,     "Calculate neurons" );
    PERFORMANCE_ADD( PERFORMANCE_SAVE_XML_FILE,         "Save Xml File" );

    PERFORMANCE_ENTER( PERFORMANCE_LOAD_XML_FILE );

    // Brain checkpoints next to the configuration, read when the creatures get their slots
    NeuralPopulation::Instance().SetBrainDirectory(m_apiDir + std::string("/brains"));

    this->Storage().LoadFromFile(m_cfgFilePath);
    this->PulseChanged(true);

    m_Probe.Initialize(m_apiDir + std::string("/probe"));
    if (m_Probe.GetStartSpeed() >= 0)
    {
        m_Widgets.SetSimulationSpeedIndex(m_Probe.GetStartSpeed());
    }

    PERFORMANCE_LEAVE( PERFORMANCE_LOAD_XML_FILE );

    // @todo Remove Lua test
    //this->Script().RunString("CF:GetProperty('Application/EntityFactory/Unknown[0].CastRays').Number = 1");
    //this->Script().RunString("CF:GetProperty('Application/EntityFactory/Unknown[1].CastRays').Number = 1");

#if defined(_OPENMP)
    LOGGER( LOG_INFO << "OpenMP Enabled Version:" << _OPENMP );
#else
    LOGGER( LOG_INFO << "OpenMP Disabled" );
#endif
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void Application::ProcesseEvents(const std::optional<sf::Event>& event)
{
    // get the current mouse position in the window
    sf::Vector2i pixelPos = sf::Mouse::getPosition(m_Window);

    // convert it to world coordinates
    sf::Vector2f worldPos = m_Window.mapPixelToCoords(pixelPos);

    // catch window close event
    if (event->is<sf::Event::Closed>())
    {
        LOGGER( LOG_INFO << "Application closed event" );
        Shutdown();
    }

    // catch the resize events
    if (const auto* eventResized = event->getIf<sf::Event::Resized>())
    {
        // update the view to the new size of the window
        sf::FloatRect visibleArea(sf::Vector2f(0,0), sf::Vector2f(eventResized->size));
        m_Window.setView(sf::View(visibleArea));
    }

    // catch MouseWheel event
    else if (const auto* eventMouseWheelScrolled = event->getIf<sf::Event::MouseWheelScrolled>())
    {
        if (eventMouseWheelScrolled->delta > 0)
        {
            ZoomViewAt({ eventMouseWheelScrolled->position.x, eventMouseWheelScrolled->position.y }, m_Window, (1.f / m_zoomAmount));
        }
        else if (eventMouseWheelScrolled->delta < 0)
        {
            ZoomViewAt({ eventMouseWheelScrolled->position.x, eventMouseWheelScrolled->position.y }, m_Window, m_zoomAmount);
        }
    }

    else if (const auto* eventMousePressed = event->getIf<sf::Event::MouseButtonPressed>())
    {
        if ((eventMousePressed->button == sf::Mouse::Button::Left) && (m_Widgets.MouseOnGui() == false))
        {
            if (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_EDIT_WORLD)
            {
                // Creatures first, they are selected and dragged by the world
                const EntityShell* entity = m_World.MouseDown(worldPos.x, worldPos.y);

                if (entity != nullptr)
                {
                    m_EnvironmentEditor.Deselect();
                    m_editEntity = entity;
                }
                else
                {
                    m_editEntity = nullptr;

                    // Pick radius of 8 screen pixels, independent of the zoom
                    const float pixelToWorld = m_Window.getView().getSize().x / (float)m_Window.getSize().x;
                    const bool control = sf::Keyboard::isKeyPressed(sf::Keyboard::Key::LControl) || sf::Keyboard::isKeyPressed(sf::Keyboard::Key::RControl);
                    m_EnvironmentEditor.MouseDown(worldPos, 8.0F * pixelToWorld, control);
                }
            }
            else if (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_SEL_ENTITY)
            {
                // Click event, not the global button state: a press outside the drawing
                // area (title bar, other program) has no release event for this window
                (void)m_World.MouseDown(worldPos.x, worldPos.y);
            }
            else if (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_ADD_ENTITY)
            {
                // One creature per click
                (void)m_EntityFactory.Create(worldPos.x, worldPos.y, 0);
            }
            else if (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_ADD_ENERGY)
            {
                (void)m_EnergyPointsFactory.CreatePoint(codeframe::Point2D<int>(worldPos));
            }
            else if (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_ADD_ZONE)
            {
                // Level 1 square, shaped afterwards in the edit mode
                (void)m_Zones.CreateShape(worldPos, 1);
            }
        }
    }

    else if (event->is<sf::Event::MouseButtonReleased>())
    {
        m_World.MouseUp(worldPos.x, worldPos.y);
        m_EnvironmentEditor.MouseUp();

        if (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_ADD_LINE)
        {
            if (lineCreateState == 1)
            {
                lineCreateState = 2;
                startPoint = worldPos;
            }
        }
    }

    // A drag ends when the window loses the focus, its release goes elsewhere
    else if (event->is<sf::Event::FocusLost>())
    {
        m_World.MouseUp(worldPos.x, worldPos.y);
        m_EnvironmentEditor.MouseUp();
    }

    else if (event->is<sf::Event::MouseMoved>())
    {
        m_World.MouseMove(worldPos.x, worldPos.y);
        m_EnvironmentEditor.MouseMove(worldPos);

        if(m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_ADD_LINE)
        {
            if(lineCreateState == 2)
            {
                endPoint = worldPos;
            }
        }
    }

    else if (const auto* eventKeyPressed = event->getIf<sf::Event::KeyPressed>())
    {
        m_Widgets.GetVisionViewerWidget().OnKeyPressed(eventKeyPressed->code);

        // Keys typed into GUI fields (e.g. property editor) must not edit the world
        if ((ImGui::GetIO().WantCaptureKeyboard == false) &&
            (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_EDIT_WORLD))
        {
            if (eventKeyPressed->code == sf::Keyboard::Key::Delete)
            {
                if (m_EnvironmentEditor.HasSelection())
                {
                    m_EnvironmentEditor.DeleteSelected();
                }
                else if (m_editEntity != nullptr)
                {
                    // The creature may have died meanwhile, only an existing one is removed
                    smart_ptr<Entity> entity = m_EntityFactory.Find(m_editEntity);

                    if (smart_ptr_isValid(entity))
                    {
                        (void)m_EntityFactory.Dispose(entity);
                    }
                    m_editEntity = nullptr;
                }
            }
            else if (eventKeyPressed->code == sf::Keyboard::Key::Escape)
            {
                m_EnvironmentEditor.Deselect();
                m_editEntity = nullptr;
            }
        }
    }

    else if (const auto* eventKeyPressed = event->getIf<sf::Event::KeyReleased>())
    {
        m_Widgets.GetVisionViewerWidget().OnKeyReleased(eventKeyPressed->code);
    }

    m_Widgets.HandleEvent(event);
}

/*****************************************************************************/
/**
  * @brief Brain export requested in the toolbox, between simulation steps
 **
******************************************************************************/
void Application::ProcesseExport()
{
    const GUIWidgetsLayer::ExportRequest request = m_Widgets.TakeExportRequest();

    if (request == GUIWidgetsLayer::EXPORT_NONE)
    {
        return;
    }

    const std::string exportDir = m_apiDir + std::string("/export");
    std::string       path;

    if (request == GUIWidgetsLayer::EXPORT_BEST)
    {
        path = m_EntityFactory.ExportBest(exportDir);
    }
    else
    {
        smart_ptr<Entity> entity = smart_dynamic_pointer_cast<Entity>(m_EntityFactory.GetSelected());

        if (smart_ptr_isValid(entity))
        {
            path = m_EntityFactory.ExportBrain(*entity, exportDir);
        }
    }

    const std::size_t slash = path.find_last_of("/\\");
    m_Widgets.SetExportResult(path.empty() ? std::string("Not exported, see log") :
                              std::string("Saved ") + path.substr((slash == std::string::npos) ? 0U : slash + 1U));
}

/*****************************************************************************/
/**
  * @brief One simulation step of 1/60 s: physics, senses, networks, life
 **
******************************************************************************/
void Application::SimulationStep()
{
    PERFORMANCE_ENTER( PERFORMANCE_BOX2D_FULL_PHYSIC_SYM );

    /** Simulate the world */
    m_World.PhysisStep(m_Window);

    PERFORMANCE_LEAVE( PERFORMANCE_BOX2D_FULL_PHYSIC_SYM );

    PERFORMANCE_ENTER( PERFORMANCE_CALCULATE_NEURONS );

    m_EntityFactory.CalculateNeuralNetworks();

    PERFORMANCE_LEAVE( PERFORMANCE_CALCULATE_NEURONS );

    m_World.synchronize();

    // Gates, doors and sweepers get their velocity for the next step
    m_Mechanisms.Update(STEP_TIME);

    // Fruit eaten or rotten, plants grow, age and spread
    m_Flora.Update(STEP_TIME);

    // Critters caught or starved, run, graze and multiply
    m_Fauna.Update(STEP_TIME);

    // Eaten points and dead creatures are removed outside of the Box2D step
    m_Zones.Update(m_EntityFactory);
    m_EnergyPointsFactory.Update();
    m_EntityFactory.UpdateLife();

    m_Probe.OnStep(m_EntityFactory, m_EnergyPointsFactory, m_Zones, m_Mechanisms, m_Flora, m_Fauna);
}

/*****************************************************************************/
/**
  * @brief Saves the configuration and brains, closes the window. Window close
  *        and the step limit of an unattended probe run
 **
******************************************************************************/
void Application::Shutdown()
{
    if (m_Window.isOpen() == false)
    {
        return;
    }

    codeframe::ReferenceManager::LogUnresolvedReferences();

    // Add fps note to performance log
    std::string note  = std::string("FPS="  ) + m_Widgets.GetInformationWidget().FpsToString();
                note += std::string(", CNT=") + utilities::math::IntToStr(m_EntityFactory.Count());
                note += std::string(", SPS=") + utilities::math::IntToStr((int)m_lastStepsPerSecond);
    PerformanceLogger::GetInstance().AddNote(note);

    PERFORMANCE_ENTER( PERFORMANCE_SAVE_XML_FILE );
    m_EntityFactory.SaveBrains();
    this->Storage().SaveToFile(m_cfgFilePath);
    PERFORMANCE_LEAVE( PERFORMANCE_SAVE_XML_FILE );

    PERFORMANCE_SAVE( m_perFilePath );
    m_Window.close();
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void Application::ProcesseLogic()
{
    // Unattended probe run finished
    if (m_Probe.WantsQuit() == true)
    {
        LOGGER( LOG_INFO << "Probe step limit reached at step " << std::to_string(m_Probe.GetStep()) );
        Shutdown();
        return;
    }

    ProcesseExport();

    // get the current mouse position in the window
    sf::Vector2i pixelPos = sf::Mouse::getPosition(m_Window);

    // convert it to world coordinates
    sf::Vector2f worldPos = m_Window.mapPixelToCoords(pixelPos);

    if (m_Widgets.MouseOnGui() == false)
    {
        if (sf::Mouse::isButtonPressed( sf::Mouse::Button::Left ))
        {
            if (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_ADD_LINE)
            {
                if (lineCreateState == 0)
                {
                    startPoint = worldPos;
                    lineCreateState = 1;
                }
                else if (lineCreateState == 2)
                {
                    lineCreateState = 0;

                    // Create solid line
                    m_ConstElementsFactory.CreateLine(codeframe::Point2D<int>( startPoint ), codeframe::Point2D<int>( endPoint ));
                }
            }
            else
            {
                startPoint = worldPos;
                endPoint = worldPos;
            }
        }
    }

    // --- Simulation: fixed steps, as many as the chosen speed asks for ---
    const float frameSeconds = m_frameClock.restart().asSeconds();
    const int   speed        = m_Widgets.GetSimulationSpeed(); // 0 pause, >0 multiplier, <0 as fast as possible
    uint32_t    steps        = 0U;
    sf::Clock   budgetClock;

    // Parallel creatures pay off only when many steps run per frame, idle threads would busy wait
    const bool parallel = (speed < 0) || (speed >= PARALLEL_FROM_SPEED);
    m_World.SetParallel(parallel);
    m_EntityFactory.SetParallel(parallel);

    if (speed > 0)
    {
        m_stepAccumulator += frameSeconds * (float)speed;

        while ((m_stepAccumulator >= STEP_TIME) && (budgetClock.getElapsedTime() < FRAME_STEP_BUDGET) && (m_Probe.WantsQuit() == false))
        {
            SimulationStep();
            m_stepAccumulator -= STEP_TIME;
            steps++;
        }

        // Machine can not keep up with the chosen speed, do not pile up a backlog
        if (budgetClock.getElapsedTime() >= FRAME_STEP_BUDGET)
        {
            m_stepAccumulator = 0.0F;
        }
    }
    else if (speed < 0)
    {
        do
        {
            SimulationStep();
            steps++;
        } while ((budgetClock.getElapsedTime() < FRAME_STEP_BUDGET) && (m_Probe.WantsQuit() == false));
    }
    else
    {
        m_stepAccumulator = 0.0F;
    }

    // Measured rate, shown in the toolbox
    m_statSteps   += steps;
    m_statSeconds += frameSeconds;
    if (m_statSeconds >= 1.0F)
    {
        m_lastStepsPerSecond = (float)m_statSteps / m_statSeconds;
        m_Widgets.SetSimulationStats( m_lastStepsPerSecond, m_lastStepsPerSecond * STEP_TIME );
        m_statSteps   = 0U;
        m_statSeconds = 0.0F;
    }

    // --- Rendering, once per frame ---
    PERFORMANCE_ENTER( PERFORMANCE_RENDER_GRAPHIC );

    m_Window.clear();

    // Selection highlight belongs to the edit mode only
    if (m_Widgets.GetMouseModeId() != GUIWidgetsLayer::MOUSE_MODE_EDIT_WORLD)
    {
        m_EnvironmentEditor.Deselect();
    }
    m_EnvironmentEditor.Update();

    m_Zones.Refresh(); // zone edits show also while paused
    m_Window.draw(m_Zones);
    m_World.draw(m_Window, sf::RenderStates::Default);
    m_Window.draw(m_EnvironmentEditor);

    if (m_Widgets.GetMouseModeId() == GUIWidgetsLayer::MOUSE_MODE_ADD_LINE)
    {
        if (lineCreateState == 2)
        {
            sf::Vertex line[] =
            {
                sf::Vertex{startPoint},
                sf::Vertex{endPoint}
            };

            m_Window.draw(line, 2, sf::PrimitiveType::Lines);
        }
    }

    m_Widgets.Draw();

    m_Probe.OnFrame(m_Window);

    m_Window.display();

    PERFORMANCE_LEAVE( PERFORMANCE_RENDER_GRAPHIC );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
void Application::ZoomViewAt( sf::Vector2i pixel, sf::RenderWindow& window, const float zoom )
{
	const sf::Vector2f beforeCoord{ window.mapPixelToCoords(pixel) };
	sf::View view{ window.getView() };
	view.zoom(zoom);
	window.setView(view);
	const sf::Vector2f afterCoord{ window.mapPixelToCoords(pixel) };
	const sf::Vector2f offsetCoords{ beforeCoord - afterCoord };
	view.move(offsetCoords);
	window.setView(view);
}
