#include "environment_mechanisms.hpp"

#include <set>

using namespace codeframe;

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnvironmentMechanisms::EnvironmentMechanisms( const std::string& name, ObjectNode* parent ) :
    ObjectContainer( name, parent ),
    Enabled( this, "Enabled", true, cPropertyInfo().Kind( KIND_LOGIC ).Description("Gates, doors and sweepers move. Off: they stop where they are") ),
    m_time( 0.0F )
{
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<Mechanism> EnvironmentMechanisms::CreateMechanism( const std::string& kind, const codeframe::Point2D<int>& position )
{
    smart_ptr<Mechanism> obj = smart_ptr<Mechanism>( new Mechanism( "mechanism" ) );

    obj->KindName = kind;
    obj->Position.GetValue() = position;

    (void)InsertObject( obj );
    signalElementAdd.Emit( obj );

    return obj;
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
smart_ptr<Mechanism> EnvironmentMechanisms::GetMechanism( const unsigned int index )
{
    return smart_dynamic_pointer_cast<Mechanism>( Get( index ) );
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
bool EnvironmentMechanisms::Dispose( smart_ptr<codeframe::ObjectNode> obj )
{
    smart_ptr<ConstElement> element = smart_dynamic_pointer_cast<ConstElement>( obj );

    if (smart_ptr_isValid( element ))
    {
        signalElementDel.Emit( element );
    }

    return ObjectContainer::Dispose( obj );
}

/*****************************************************************************/
/**
  * @brief All parts move for the next step, then every pressed plate holds
  *        the doors of its link open
 **
******************************************************************************/
void EnvironmentMechanisms::Update( const float stepTime )
{
    if ((bool)Enabled == false)
    {
        // Kinematic parts keep their velocity, stop them
        for (unsigned int n = 0U; n < Count(); n++)
        {
            smart_ptr<Mechanism> mechanism = GetMechanism( n );

            if (smart_ptr_isValid( mechanism ) && ((b2Body*)nullptr != mechanism->GetDescriptor().Body) &&
                (mechanism->GetDescriptor().Body->GetType() == b2_kinematicBody))
            {
                mechanism->GetDescriptor().Body->SetLinearVelocity( b2Vec2( 0.0F, 0.0F ) );
                mechanism->GetDescriptor().Body->SetAngularVelocity( 0.0F );
            }
        }
        return;
    }

    m_time += stepTime;

    std::set<int> pressedLinks;

    for (unsigned int n = 0U; n < Count(); n++)
    {
        smart_ptr<Mechanism> mechanism = GetMechanism( n );

        if (smart_ptr_isValid( mechanism ))
        {
            mechanism->Update( m_time, stepTime );

            if ((mechanism->GetKind() == Mechanism::Kind::PLATE) && mechanism->IsPressed())
            {
                pressedLinks.insert( (int)mechanism->Link );
            }
        }
    }

    if (pressedLinks.empty())
    {
        return;
    }

    for (unsigned int n = 0U; n < Count(); n++)
    {
        smart_ptr<Mechanism> mechanism = GetMechanism( n );

        if (smart_ptr_isValid( mechanism ) && (mechanism->GetKind() == Mechanism::Kind::DOOR) &&
            (pressedLinks.count( (int)mechanism->Link ) > 0U))
        {
            mechanism->Trigger();
        }
    }
}

/*****************************************************************************/
/**
  * @brief
 **
******************************************************************************/
EnvironmentMechanisms::Statistics EnvironmentMechanisms::GetStatistics()
{
    static constexpr float MOVED_PX = 40.0F;

    Statistics statistics;

    for (unsigned int n = 0U; n < Count(); n++)
    {
        smart_ptr<Mechanism> mechanism = GetMechanism( n );

        if (smart_ptr_isValid( mechanism ) == false)
        {
            continue;
        }

        statistics.mechanisms++;

        switch (mechanism->GetKind())
        {
            case Mechanism::Kind::PLATE:
                statistics.platePresses += mechanism->GetPresses();
                break;
            case Mechanism::Kind::DOOR:
                statistics.doorOpenings += mechanism->GetOpenings();
                statistics.doorsOpen    += (mechanism->GetOpenness() > 0.5F) ? 1U : 0U;
                break;
            case Mechanism::Kind::GATE:
                statistics.gatesOpen += (mechanism->GetOpenness() > 0.5F) ? 1U : 0U;
                break;
            case Mechanism::Kind::BOULDER:
                statistics.boulders++;
                statistics.bouldersMoved += (mechanism->GetDisplacement() > MOVED_PX) ? 1U : 0U;
                statistics.boulderResets += mechanism->GetResets();
                break;
            default:
                break;
        }
    }
    return statistics;
}

/*****************************************************************************/
/**
  * @brief Recreates parts stored in the configuration, the properties are
  *        loaded afterwards and the body is rebuilt from them
 **
******************************************************************************/
smart_ptr<codeframe::Object> EnvironmentMechanisms::Create(
                                                            const std::string& className,
                                                            const std::string& objName,
                                                            const std::vector<codeframe::VariantValue>& params
                                                           )
{
    (void)params;

    if (className == "Mechanism")
    {
        smart_ptr<Mechanism> obj = smart_ptr<Mechanism>( new Mechanism( objName ) );

        (void)InsertObject( obj );
        signalElementAdd.Emit( obj );

        return obj;
    }

    return smart_ptr<codeframe::Object>();
}
